//! Keep the factored basis, solve workspace, pricing, recomputation, trust, and singular-refactorisation fallback in lockstep across every basis change and backtrack, because a deterministic engine would replay into the same singular basis without making the first change tabu.

mod fallback {
    //! Keep the last clean refactorisation's basis and weights in a shared snapshot that updates in place when unshared, avoiding repeated allocations across refactorisations while remaining cheap to hold.

    use std::sync::Arc;

    use crate::dual::pivot;
    use crate::dual::{pricing, pricing_weight as weight};
    use crate::state::partition;
    use crate::{invariant, state};

    // The basis of the last refactorisation that needed no repair, and the first basis change made
    // after it. A singular refactorisation goes back to it with that change forbidden: the
    // iterations are deterministic, so without it the same pivots would replay into the same
    // singular basis. Shared, so that a hold copies it for free: only a factorisation replaces it.
    #[derive(Clone, Debug, PartialEq)]
    pub(super) enum Fallback {
        Empty,
        // Saved, and not left yet: going back would rebuild the same singular basis.
        Saved(Arc<Saved>),
        Left(Arc<Saved>, pivot::Change),
    }

    impl Fallback {
        pub(super) fn save(&mut self, partition: &partition::Partition, weights: &weight::Weights) {
            let mut reused = match std::mem::replace(self, Fallback::Empty) {
                Fallback::Saved(arc) | Fallback::Left(arc, _) => Some(arc),
                Fallback::Empty => None,
            };
            if let Some(arc) = reused.as_mut()
                && let Some(saved) = Arc::get_mut(arc)
            {
                saved.update(partition, weights);
                if let Some(arc) = reused {
                    *self = Fallback::Saved(arc);
                }
                return;
            }
            *self = Fallback::Saved(Arc::new(Saved::new(partition, weights)));
        }

        pub(super) fn changed(&mut self, change: pivot::Change) {
            *self = match std::mem::replace(self, Fallback::Empty) {
                Fallback::Saved(saved) => Fallback::Left(saved, change),
                kept @ (Fallback::Empty | Fallback::Left(..)) => kept,
            };
        }

        pub(super) fn take(&mut self) -> Option<(Saved, pivot::Change)> {
            match std::mem::replace(self, Fallback::Empty) {
                Fallback::Left(saved, change) => Some((Arc::unwrap_or_clone(saved), change)),
                Fallback::Empty | Fallback::Saved(_) => None,
            }
        }
    }

    // A basis that factorised without repair, with its weights and where they came from.
    #[derive(Clone, Debug, PartialEq)]
    pub(super) struct Saved {
        partition: partition::Partition,
        weights: Vec<f64>,
        provenance: weight::Provenance,
    }

    impl Saved {
        fn new(partition: &partition::Partition, weights: &weight::Weights) -> Saved {
            Saved {
                partition: partition.clone(),
                weights: weights.values().to_vec(),
                provenance: weights.provenance(),
            }
        }

        fn update(&mut self, partition: &partition::Partition, weights: &weight::Weights) {
            self.partition.clone_from(partition);
            self.weights.clear();
            self.weights.extend_from_slice(weights.values());
            self.provenance = weights.provenance();
        }

        // Puts the iterate back on this basis and its weights; the factor is the caller's to rebuild.
        pub(super) fn restore(
            self,
            state: &mut state::State,
            pricing: &mut pricing::Pricing,
        ) -> Result<(), invariant::Error> {
            state.placement().restore(self.partition)?;
            pricing.restore((&self.weights, self.provenance))
        }
    }

    #[cfg(test)]
    mod tests {
        use std::sync::Arc;

        use crate::dual::basis::fallback;
        use crate::dual::pivot;
        use crate::dual::{pricing, pricing_weight as weight};
        use crate::index;
        use crate::index::Key as _;
        use crate::state::partition;

        #[test]
        fn save_reuses_unique_snapshot_and_isolates_shared_hold() {
            let mut p1 = partition::Partition::slack(3, 2);
            let mut p2 = p1.clone();
            p2.exchange(
                index::Position::from_slot(0),
                index::Var::from_slot(0),
                partition::Status::Lower,
            )
            .unwrap();
            let w1 = weight::Weights::new((2, 3), pricing::Mode::Dse);
            let mut w2 = weight::Weights::new((2, 3), pricing::Mode::Dse);
            w2.mark_unweighed();

            let mut fb = fallback::Fallback::Empty;
            fb.save(&p1, &w1);
            let ptr_before = match &fb {
                fallback::Fallback::Saved(arc) => Arc::as_ptr(arc),
                _ => panic!("expected saved"),
            };
            let change =
                pivot::Change::new(index::Position::from_slot(0), index::Var::from_slot(0));
            fb.changed(change);

            // Unshared: `save` reuses the same Arc allocation in place.
            fb.save(&p2, &w2);
            let ptr_reused = match &fb {
                fallback::Fallback::Saved(arc) => Arc::as_ptr(arc),
                _ => panic!("expected saved"),
            };
            assert_eq!(ptr_before, ptr_reused);

            // Shared (held): `save` allocates a fresh snapshot and leaves the held snapshot untouched.
            let held = fb.clone();
            p1.exchange(
                index::Position::from_slot(1),
                index::Var::from_slot(1),
                partition::Status::Upper,
            )
            .unwrap();
            fb.save(&p1, &w1);
            let ptr_fresh = match &fb {
                fallback::Fallback::Saved(arc) => Arc::as_ptr(arc),
                _ => panic!("expected saved"),
            };
            assert_ne!(ptr_reused, ptr_fresh);
            assert_ne!(fb, held);
        }
    }
}
mod pivoting {
    //! Per-pivot solves for dual steepest-edge pricing.
    //!
    //! The tau solve is skipped under Devex; the Devex framework check and leaving-row weight refresh and error estimate are wired here; work counted by purpose.
    //!
    //! # References
    //!
    //! - John J. Forrest, Donald Goldfarb (1992). Steepest-edge simplex algorithms for linear programming. Mathematical Programming 57(1-3):341-374.
    //! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

    use super::fallback;
    use crate::dual::{inverse, iteration, pivot, trust, workspace};
    use crate::dual::{pricing, pricing_weight as weight};
    use crate::factor::policy;
    use crate::{index, invariant, scale, state, tolerance};

    // One pivot's work on the factored basis: the pivot row, the entering column, the columns the
    // weight update and the flips need, and the exchange that ends it.
    pub(crate) struct Pivoting<'b> {
        inverse: &'b mut inverse::Inverse,
        workspace: &'b mut workspace::Workspace,
        pricing: &'b mut pricing::Pricing,
        fallback: &'b mut fallback::Fallback,
        trust: &'b mut trust::Trust,
        tolerances: tolerance::Pricing,
    }

    impl<'b> Pivoting<'b> {
        pub(super) fn new(
            inverse: &'b mut inverse::Inverse,
            workspace: &'b mut workspace::Workspace,
            pricing: &'b mut pricing::Pricing,
            fallback: &'b mut fallback::Fallback,
            trust: &'b mut trust::Trust,
            tolerances: tolerance::Pricing,
        ) -> Pivoting<'b> {
            Pivoting {
                inverse,
                workspace,
                pricing,
                fallback,
                trust,
                tolerances,
            }
        }

        // BTRAN for ρ_r, and the leaving row's carried weight measured against ‖ρ_r‖² and refreshed
        // under steepest edge.
        pub(crate) fn btran(
            self,
            position: index::Position,
        ) -> Result<weight::Refresh, invariant::Error> {
            self.workspace.btran_unit(self.inverse, position)?;
            let touched = self.inverse.last_touched();
            self.pricing
                .refresh(position, self.workspace.rho(), touched, self.tolerances)
        }

        // PRICE for the pivot row α_r from the ρ_r of the last BTRAN, against which Devex weights
        // check the leaving row's, leaving `workspace.row()` tidy.
        #[cfg(test)]
        pub(crate) fn price(
            self,
            scaling: &scale::Scaling,
            state: &state::State,
            position: index::Position,
        ) -> Result<(), invariant::Error> {
            self.workspace.price(scaling, state)?;
            if self.pricing.mode() == pricing::Mode::Devex {
                let _ = self.pricing.check(
                    position,
                    state.partition(),
                    self.workspace.row(),
                    self.tolerances.devex_reset,
                )?;
            }
            Ok(())
        }

        // PRICE for the pivot row α_r when the caller immediately passes `workspace.row_mut()` to the
        // ratio test. Under steepest edge, leaves dense row-wise output untidy so `choose_mut` can
        // fuse tidying with breakpoint collection.
        pub(crate) fn price_for_ratio(
            self,
            scaling: &scale::Scaling,
            state: &state::State,
            position: index::Position,
        ) -> Result<(), invariant::Error> {
            let before = self.workspace.priced_total();
            let reset_work = if self.pricing.mode() == pricing::Mode::Devex {
                self.workspace.price(scaling, state)?;
                self.pricing.check(
                    position,
                    state.partition(),
                    self.workspace.row(),
                    self.tolerances.devex_reset,
                )?
            } else {
                self.workspace.price_for_ratio(scaling, state)?;
                0
            };
            let price_work = self.workspace.priced_total().saturating_sub(before);
            let row_nnz = u64::try_from(self.workspace.row().count()).unwrap_or(u64::MAX);
            self.pricing.record_price(price_work, row_nnz, reset_work);
            Ok(())
        }

        // Weighs every position afresh where a recall left it due, before CHUZR reads the weights,
        // while the factor is current.
        pub(crate) fn renew(self) -> Result<iteration::Work, invariant::Error> {
            if self.inverse.status() != inverse::Status::Factored {
                return Ok(iteration::Work::NONE);
            }
            self.pricing
                .renew(self.inverse, self.workspace, self.tolerances)
        }

        // FTRAN for α_q; returns α_q[r], the pivot as the fresh solve computes it.
        pub(crate) fn column(
            self,
            scaling: &scale::Scaling,
            position: index::Position,
            entering: index::Var,
        ) -> Result<f64, invariant::Error> {
            self.workspace
                .ftran_entering(self.inverse, scaling, entering)?;
            self.pricing.record_entering(self.inverse.last_touched());

            self.workspace
                .column()
                .value(position)
                .ok_or(invariant::Error {
                    at: "pivoting::column",
                })
        }

        // τ for the weight update, which Devex weights do without, and the combined column of the
        // flips.
        pub(crate) fn update_columns(
            self,
            scaling: &scale::Scaling,
            state: &state::State,
            flips: &[index::Var],
        ) -> Result<(), invariant::Error> {
            let (tau_work, tau_nnz) = if self.pricing.mode() == pricing::Mode::Dse {
                self.workspace.ftran_tau(self.inverse)?;
                (
                    self.inverse.last_touched(),
                    u64::try_from(self.workspace.tau().count()).unwrap_or(u64::MAX),
                )
            } else {
                (0, 0)
            };
            self.workspace
                .ftran_flips(self.inverse, scaling, state, flips)?;
            let (flips_work, flips_nnz) = if flips.is_empty() {
                (0, 0)
            } else {
                (
                    self.inverse.last_touched(),
                    u64::try_from(self.workspace.flip().count()).unwrap_or(u64::MAX),
                )
            };
            self.pricing
                .record_update_columns(tau_work, tau_nnz, flips_work, flips_nnz);
            Ok(())
        }

        // The weights and the factor after `entering` takes `position` from `leaving`, with the dual
        // objective gain the work account weighs.
        pub(crate) fn exchange(
            self,
            position: index::Position,
            leaving: index::Var,
            (entering, gain): (index::Var, f64),
        ) -> Result<Option<policy::Reason>, invariant::Error> {
            self.fallback
                .changed(pivot::Change::new(position, entering));
            let alpha = self
                .workspace
                .column()
                .value(position)
                .ok_or(invariant::Error {
                    at: "pivoting::exchange",
                })?;

            self.pricing.update(
                weight::Update::new(position, alpha),
                self.workspace.column(),
                self.workspace.tau(),
                self.tolerances,
            )?;
            self.pricing.exchanged(leaving, entering)?;
            self.pricing.pivoted(self.workspace.column().count(), gain);
            self.pricing
                .touch(&[self.workspace.column(), self.workspace.flip()])?;
            self.trust.updated();

            self.inverse.update(position)
        }
    }
}
mod verification {
    //! Refactorise-and-check with logical repair of a singular basis. Refactorise a batch of appended rows once while owing, counting and saving what appending them one at a time would, because a caller that prices the engine's counters keeps its path and saves only the refactorisations.
    //!
    //! Typed rebuild reasons, verification on the current factor before refactorising (including dual-only verification after cost restoration that preserves CHUZR when no nonbasic flips), a sampled all-ones solve-error test with a cache, and batch-cut rowwise charging (`Rowwise`).
    //!
    //! # References
    //!
    //! - Uwe H. Suhl, Leena M. Suhl (1990). Computing sparse LU factorizations for large-scale linear programming bases. ORSA Journal on Computing 2(4):325-335.
    //! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

    use std::sync::atomic::AtomicBool;

    use super::fallback;
    use crate::dual::{basis, inverse, iteration, pivot, pricing, recompute, trust, workspace};
    use crate::factor::{self, policy, route};
    use crate::index::Key as _;
    use crate::{counter, index, invariant, outcome, scale, state, tolerance};

    // Rebuilding the factored basis and deciding whether the iterate on it can be trusted: the
    // refactorisation, the checks after it, the way back from a singular basis, and the
    // refactorisations outside the iterations, for a snapshot's basis or an appended row.
    pub(crate) struct Verification<'b> {
        inverse: &'b mut inverse::Inverse,
        workspace: &'b mut workspace::Workspace,
        pricing: &'b mut pricing::Pricing,
        recompute: &'b mut recompute::Recompute,
        fallback: &'b mut fallback::Fallback,
        check: trust::Check,
        tolerances: tolerance::Tolerances,
    }

    impl<'b> Verification<'b> {
        pub(super) fn new(
            inverse: &'b mut inverse::Inverse,
            workspace: &'b mut workspace::Workspace,
            pricing: &'b mut pricing::Pricing,
            recompute: &'b mut recompute::Recompute,
            fallback: &'b mut fallback::Fallback,
            check: trust::Check,
            tolerances: tolerance::Tolerances,
        ) -> Verification<'b> {
            Verification {
                inverse,
                workspace,
                pricing,
                recompute,
                fallback,
                check,
                tolerances,
            }
        }

        pub(crate) fn refactor(
            &mut self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            reason: Option<policy::Reason>,
            cancel: Option<&AtomicBool>,
        ) -> Result<Option<iteration::Work>, invariant::Error> {
            self.pricing.invalidate();
            self.inverse.settle();

            if self.factorise(state, scaling, counters, reason, cancel)?
                == factor::Factorised::Cancelled
            {
                return Ok(None);
            }
            Ok(Some(iteration::Work::refactor(scaling.rows())))
        }

        // Factorise an unweighed starting (e.g. crashed) basis and weigh every row when factor
        // nonzeros fit inside the work budget to match `Verification::load` without carried weights.
        pub(crate) fn start_unweighed(
            &mut self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            cancel: Option<&AtomicBool>,
        ) -> Result<Option<iteration::Work>, invariant::Error> {
            let coverage = self.pricing.load(None);
            let Some(refactored) = self.refactor(state, scaling, counters, None, cancel)? else {
                return Ok(None);
            };
            let structurals = match state.partition().has_structurals(scaling.structurals()) {
                true => pricing::StructuralPresence::Present,
                false => pricing::StructuralPresence::Absent,
            };
            if coverage == pricing::Coverage::None
                && structurals == pricing::StructuralPresence::Absent
            {
                self.pricing.mark_exact();
            }
            let reweighed = self.pricing.reweigh(
                coverage.stale(scaling.rows(), self.inverse.factor_nonzeros(), structurals),
                self.inverse,
                self.workspace,
                self.tolerances.pricing.dse_weight_floor,
            )?;

            Ok(Some(refactored.plus(reweighed)))
        }

        // A basis loaded from a snapshot: refactored, with the snapshot's weights where it carries
        // them and exact or slack-basis ones elsewhere, and the positions it lists as stale weighed
        // afresh.
        pub(crate) fn load(
            &mut self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            carried: Option<&crate::basis::Carried>,
        ) -> Result<iteration::Work, invariant::Error> {
            let coverage = self.pricing.load(carried);
            let Some(refactored) =
                self.refactor(state, scaling, counters, Some(policy::Reason::Load), None)?
            else {
                return Err(invariant::Error {
                    at: "verification::load",
                });
            };
            let structurals = match state.partition().has_structurals(scaling.structurals()) {
                true => pricing::StructuralPresence::Present,
                false => pricing::StructuralPresence::Absent,
            };
            if coverage == pricing::Coverage::None
                && structurals == pricing::StructuralPresence::Absent
            {
                self.pricing.mark_exact();
            }

            let reweighed = self.pricing.reweigh(
                coverage.stale(scaling.rows(), self.inverse.factor_nonzeros(), structurals),
                self.inverse,
                self.workspace,
                self.tolerances.pricing.dse_weight_floor,
            )?;
            let stale = carried.map_or(&[][..], crate::basis::Carried::stale);
            if stale.is_empty() {
                return Ok(refactored.plus(reweighed));
            }
            let relisted = self.pricing.reweigh_listed(
                stale,
                self.inverse,
                self.workspace,
                self.tolerances.pricing.dse_weight_floor,
            )?;
            Ok(refactored.plus(reweighed).plus(relisted))
        }

        // A row appended to the model, whose logical has taken the new basic `position`: one
        // refactorisation and that position's exact weight.
        pub(crate) fn cut(
            &mut self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            position: index::Position,
        ) -> Result<iteration::Work, invariant::Error> {
            let Some(refactored) =
                self.refactor(state, scaling, counters, Some(policy::Reason::Cut), None)?
            else {
                return Err(invariant::Error {
                    at: "verification::cut",
                });
            };
            let slot = u32::try_from(position.slot()).map_err(|_| invariant::Error {
                at: "verification::cut",
            })?;

            let reweighed = self.pricing.reweigh(
                slot..slot.saturating_add(1),
                self.inverse,
                self.workspace,
                self.tolerances.pricing.dse_weight_floor,
            )?;
            Ok(refactored.plus(reweighed))
        }

        // A batch of rows appended to the model, whose logicals have taken the `count` new basic
        // positions from `first` on: one refactorisation and those positions' exact weights.
        pub(crate) fn cuts(
            &mut self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            first: index::Position,
            count: u32,
        ) -> Result<iteration::Work, invariant::Error> {
            let Some(refactored) =
                self.refactor(state, scaling, counters, Some(policy::Reason::Cut), None)?
            else {
                return Err(invariant::Error {
                    at: "verification::cuts",
                });
            };
            let slot = u32::try_from(first.slot()).map_err(|_| invariant::Error {
                at: "verification::cuts",
            })?;

            let reweighed = self.pricing.reweigh(
                slot..slot.saturating_add(count),
                self.inverse,
                self.workspace,
                self.tolerances.pricing.dse_weight_floor,
            )?;
            Ok(refactored.plus(reweighed))
        }

        // The batch of `cuts`, counted as `cut` on each of its rows in turn would count it.
        pub(crate) fn cuts_as_rows(
            &mut self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            first: index::Position,
            count: u32,
        ) -> Result<iteration::Work, invariant::Error> {
            Rowwise::new(self).cuts(state, scaling, counters, first, count)
        }

        // Recomputes x, y and d, flipping what the fresh d left dual infeasible, and checks the
        // primal and dual residuals and the solve error. A check that fails refactorises; a fresh
        // factor that fails one raises the LU threshold, for the rest of the solve when the
        // residuals failed and for the next factorisation alone when only the test solve missed. At
        // the last threshold a solve error is conditioning no threshold cures, so the residuals alone
        // decide, and residuals that fail there are numerical trouble.
        pub(crate) fn verify(
            &mut self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            budget: &mut iteration::Budget,
            reason: policy::Reason,
            cancel: Option<&AtomicBool>,
        ) -> Result<basis::Verified, invariant::Error> {
            let verified = self.run(
                Attempt::first(reason, self.check),
                state,
                scaling,
                counters,
                budget,
                cancel,
            )?;
            if verified != basis::Verified::Carried {
                self.pricing.invalidate();
            }
            Ok(verified)
        }

        // Re-verifies after restoring true costs right on top of a clean full check on this factor:
        // keeps x_B and CHUZR intact when no nonbasic flips and the dual residual passes.
        pub(crate) fn verify_duals(
            &mut self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            budget: &mut iteration::Budget,
            reason: policy::Reason,
            cancel: Option<&AtomicBool>,
        ) -> Result<basis::Verified, invariant::Error> {
            self.run(
                Attempt::CurrentDual(reason),
                state,
                scaling,
                counters,
                budget,
                cancel,
            )
        }

        // A clean factorisation becomes the basis to fall back on. A logical that replaced a
        // structural starts from the weight of the slack basis. Pricing mode crossover is evaluated
        // here so DSE/Devex transitions only align with refactorisation boundaries.
        fn factorise(
            &mut self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            reason: Option<policy::Reason>,
            cancel: Option<&AtomicBool>,
        ) -> Result<factor::Factorised, invariant::Error> {
            let factorised = self.inverse.refactor(state, scaling, cancel)?;
            if factorised == factor::Factorised::Cancelled {
                return Ok(factor::Factorised::Cancelled);
            }
            counters.rebuilds.refactored(reason);
            if reason != Some(policy::Reason::Cut) {
                self.pricing.refactor_boundary();
            }

            let factor::Factorised::Repaired { replacements } = &factorised else {
                self.fallback
                    .save(state.partition(), self.pricing.weights());
                return Ok(factorised);
            };
            counters.rebuilds.repaired();
            for &(position, _) in replacements {
                self.pricing.reset(position)?;
            }
            Ok(factorised)
        }

        fn run(
            &mut self,
            mut attempt: Attempt,
            state: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            budget: &mut iteration::Budget,
            cancel: Option<&AtomicBool>,
        ) -> Result<basis::Verified, invariant::Error> {
            let mut moved = basis::Moved::Kept;
            self.inverse.settle();

            loop {
                if let Some(reason) = attempt.refactors() {
                    budget.charge(iteration::Work::refactor(scaling.rows()));
                    let factorised =
                        self.factorise(state, scaling, counters, Some(reason), cancel)?;
                    let singular = match factorised {
                        factor::Factorised::Repaired { .. } => {
                            attempt = attempt.repaired();
                            Some(self.singular(state, scaling, counters, budget, cancel)?)
                        }
                        factor::Factorised::Complete => None,
                        factor::Factorised::Cancelled => return Ok(basis::Verified::Cancelled),
                    };
                    moved = moved.then(match singular {
                        Some(Singular::Exhausted) => {
                            return Ok(basis::Verified::Trouble(outcome::Trouble::Singular));
                        }
                        Some(Singular::Cancelled) => return Ok(basis::Verified::Cancelled),
                        Some(Singular::Backtracked(change)) => basis::Moved::Backtracked(change),
                        Some(Singular::Repaired) => basis::Moved::Repaired,
                        None => basis::Moved::Refactored,
                    });
                }

                let (health, flipped) = self.health(attempt, state, scaling)?;
                if flipped > 0 || matches!(attempt, Attempt::Refactored(_) | Attempt::Rechecked(_))
                {
                    self.pricing.invalidate();
                }
                match (health, attempt) {
                    (recompute::Health::Clean, Attempt::Carried(_)) => {
                        return Ok(basis::Verified::Carried);
                    }
                    (recompute::Health::Clean, _) => return Ok(basis::Verified::Trusted(moved)),
                    (_, Attempt::Current(_) | Attempt::CurrentDual(_)) => {}
                    (_, Attempt::Refactored(_) | Attempt::Carried(_) | Attempt::Rechecked(_)) => {
                        let threshold = match health {
                            recompute::Health::SolveError => self.inverse.tighten_once(),
                            recompute::Health::Clean | recompute::Health::Residual => {
                                self.inverse.tighten()
                            }
                        };
                        if threshold == policy::Threshold::Strictest {
                            if let Some(rechecked) = attempt.exhausted() {
                                attempt = rechecked;
                                continue;
                            }
                            return Ok(match health {
                                recompute::Health::Residual => {
                                    basis::Verified::Trouble(outcome::Trouble::Residual)
                                }
                                recompute::Health::Clean | recompute::Health::SolveError => {
                                    basis::Verified::Trusted(moved)
                                }
                            });
                        }
                    }
                }
                attempt = attempt.next();
            }
        }

        // A carried attempt tests only the fresh factor and leaves the iterate as the pivots carried
        // it, under the drift guard; a dual-only attempt checks y and d without recomputing x when no
        // nonbasic flips; every other attempt recomputes and checks x, y and d.
        fn health(
            &mut self,
            attempt: Attempt,
            state: &mut state::State,
            scaling: &scale::Scaling,
        ) -> Result<(recompute::Health, u32), invariant::Error> {
            let (health, flipped) = match attempt {
                Attempt::Carried(_) => {
                    let solve = self.recompute.solve_error(
                        self.inverse,
                        scaling,
                        state,
                        self.tolerances.acceptance.solve_error,
                    )?;
                    (recompute::Health::of(recompute::Residual::Within, solve), 0)
                }
                Attempt::CurrentDual(_) => {
                    self.recompute
                        .check_duals(self.inverse, scaling, state, &self.tolerances)?
                }
                Attempt::Current(_) | Attempt::Refactored(_) | Attempt::Rechecked(_) => (
                    self.recompute
                        .check(self.inverse, scaling, state, &self.tolerances)?,
                    0,
                ),
            };

            #[cfg(test)]
            let health = self.inverse.health(health);
            Ok((health, flipped))
        }

        // A singular refactorisation during the iterations rebuilds the factor twice as often from
        // then on, and returns to the last basis that factorised cleanly. With nothing to return to,
        // the logical repair stands; once the update limit is at its floor, singular is where the
        // solve ends.
        fn singular(
            &mut self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            budget: &mut iteration::Budget,
            cancel: Option<&AtomicBool>,
        ) -> Result<Singular, invariant::Error> {
            if self.inverse.halve_limit() == policy::Limit::Minimum {
                return Ok(Singular::Exhausted);
            }
            let Some((saved, change)) = self.fallback.take() else {
                return Ok(Singular::Repaired);
            };

            saved.restore(state, self.pricing)?;
            budget.charge(iteration::Work::refactor(scaling.rows()));
            if self.factorise(
                state,
                scaling,
                counters,
                Some(policy::Reason::Backtrack),
                cancel,
            )? == factor::Factorised::Cancelled
            {
                return Ok(Singular::Cancelled);
            }
            Ok(Singular::Backtracked(change))
        }
    }

    // One pass of verifying the iterate: on the factor as it stands, which a suspected optimum or
    // infeasibility tries first because a warm node that pivots a few times should not pay for a
    // fresh LU at every acceptance, or after refactorising for the reason given. A routine
    // refactorisation in a solve that carries its iterate refactorises the same basis and tests only
    // the fresh factor; when that factor fails its test solve at the strictest threshold, the same
    // factor is checked in full, so that the residuals decide.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Attempt {
        Current(policy::Reason),
        // Dual-only re-check on the current factor right after `Current` verified x and working costs
        // were restored to true costs: skips recomputing x and its residual when no nonbasic flips.
        CurrentDual(policy::Reason),
        Refactored(policy::Reason),
        Carried(policy::Reason),
        Rechecked(policy::Reason),
    }

    impl Attempt {
        fn first(reason: policy::Reason, check: trust::Check) -> Attempt {
            match (reason, check) {
                (policy::Reason::PossiblyOptimal | policy::Reason::PossiblyInfeasible, _) => {
                    Attempt::Current(reason)
                }
                (
                    policy::Reason::UpdateLimit
                    | policy::Reason::FillGrowth
                    | policy::Reason::Amortised,
                    trust::Check::Guarded,
                ) => Attempt::Carried(reason),
                (
                    policy::Reason::UpdateLimit
                    | policy::Reason::FillGrowth
                    | policy::Reason::Amortised
                    | policy::Reason::PivotMismatch
                    | policy::Reason::SmallDiagonal
                    | policy::Reason::Load
                    | policy::Reason::Cut
                    | policy::Reason::Backtrack
                    | policy::Reason::SolveError
                    | policy::Reason::HiddenSlope,
                    _,
                ) => Attempt::Refactored(reason),
            }
        }

        fn refactors(self) -> Option<policy::Reason> {
            match self {
                Attempt::Refactored(reason) | Attempt::Carried(reason) => Some(reason),
                Attempt::Current(_) | Attempt::CurrentDual(_) | Attempt::Rechecked(_) => None,
            }
        }

        // A carried refactorisation that came out singular left a basis the iterate was not carried
        // on, so its fresh factor is checked in full.
        fn repaired(self) -> Attempt {
            match self {
                Attempt::Carried(reason) => Attempt::Refactored(reason),
                Attempt::Current(_)
                | Attempt::CurrentDual(_)
                | Attempt::Refactored(_)
                | Attempt::Rechecked(_) => self,
            }
        }

        // After a failed check: a suspected optimum refactorises under its own reason once, and
        // every later refactorisation is counted against the solve error.
        fn next(self) -> Attempt {
            match self {
                Attempt::Current(policy::Reason::PossiblyOptimal)
                | Attempt::CurrentDual(policy::Reason::PossiblyOptimal) => {
                    Attempt::Refactored(policy::Reason::PossiblyOptimal)
                }
                Attempt::Current(_)
                | Attempt::CurrentDual(_)
                | Attempt::Refactored(_)
                | Attempt::Carried(_)
                | Attempt::Rechecked(_) => Attempt::Refactored(policy::Reason::SolveError),
            }
        }

        // A fresh factor at the strictest threshold that still fails: a carried one is checked again
        // in full, and any other stands or falls on what its check found.
        fn exhausted(self) -> Option<Attempt> {
            match self {
                Attempt::Carried(reason) => Some(Attempt::Rechecked(reason)),
                Attempt::Current(_)
                | Attempt::CurrentDual(_)
                | Attempt::Refactored(_)
                | Attempt::Rechecked(_) => None,
            }
        }
    }

    // What a singular refactorisation during the iterations left behind.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Singular {
        // Back at the last basis that factorised cleanly; the change away from it must not be made
        // again.
        Backtracked(pivot::Change),
        // Nothing to go back to: the logicals that replaced the dependent columns stand.
        Repaired,
        // The update limit was already at its floor: singular again and again.
        Exhausted,
        // Cooperative cancellation interrupted the backtrack factorisation.
        Cancelled,
    }

    // A batch's rows appended as `Verification::cut` on each row in turn would leave the basis.
    // Every new logical is basic on its own row, so the factorisation of B with k of the rows
    // pivots them on themselves ahead of the same kernel as with all of them: each of those
    // factorisations scans what this one does, and a solve on it gives the bits of a solve on this
    // one, counted on its rows. So the weights are those solves', and the debt, the refactorisations,
    // the kernel's scans, the solves' work, the running densities and the basis saved to fall back
    // on are the appends'. So is the nonbasic rows' upkeep: the first append's rebuild over its
    // model before its factorisation, then the rebuild over each later model after it, which a
    // repair has made from the repaired partition, its own refill over the first model included.
    // Only the entries the factorisation built are this batch's own, counted as built.
    struct Rowwise<'v, 'b> {
        verification: &'v mut Verification<'b>,
    }

    impl<'v, 'b> Rowwise<'v, 'b> {
        fn new(verification: &'v mut Verification<'b>) -> Rowwise<'v, 'b> {
            Rowwise { verification }
        }

        // The `count` rows whose logicals have taken the new positions from `first` on.
        fn cuts(
            self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            first: index::Position,
            count: u32,
        ) -> Result<iteration::Work, invariant::Error> {
            let missing = invariant::Error {
                at: "rowwise::cuts",
            };
            let slot = u32::try_from(first.slot()).map_err(|_| missing)?;
            let before = scaling.rows().checked_sub(count).ok_or(missing)?;
            let last = slot.checked_add(count).and_then(|end| end.checked_sub(1));
            let (Some(last), true) = (last, before == slot) else {
                return Err(missing);
            };
            let verification = self.verification;
            verification.pricing.invalidate();
            verification.inverse.settle();

            // The first append repairs as this factorisation does, and every later one factorises
            // the repaired basis cleanly, as the second factorisation here does.
            let scanned = verification.inverse.scanned();
            let factorised = verification.factorise(
                state,
                scaling,
                counters,
                Some(policy::Reason::Cut),
                None,
            )?;
            // The model of the first row, and one past the last's.
            let (one, all) = (before as usize + 1, before as usize + count as usize + 1);
            let (scanned, later, saved) = match factorised {
                factor::Factorised::Complete => {
                    state.refilled_over(one + 1..all);
                    (scanned, count - 1, true)
                }
                factor::Factorised::Repaired { .. } if count > 1 => {
                    // The repair's refill over the whole model stands for the last append's rebuild;
                    // the first append's repair and the appends in between refill over their models.
                    state.refilled_over(one..all - 1);
                    let scanned = verification.inverse.scanned();
                    verification.factorise(
                        state,
                        scaling,
                        counters,
                        Some(policy::Reason::Cut),
                        None,
                    )?;
                    (scanned, count - 2, true)
                }
                factor::Factorised::Repaired { .. } => (scanned, 0, false),
                factor::Factorised::Cancelled => return Err(missing),
            };
            let each = verification.inverse.scanned().saturating_sub(scanned);
            verification
                .inverse
                .rescan(each.saturating_mul(u64::from(later)));
            verification.inverse.record_cut_refactors(later);
            for _ in 0..later {
                counters.rebuilds.refactored(Some(policy::Reason::Cut));
            }

            let floor = verification.tolerances.pricing.dse_weight_floor;
            let mut owed = iteration::Work::NONE;
            for at in slot..=last {
                // The last append's factorisation saved the basis before its own row was weighed.
                if at == last && saved {
                    verification
                        .fallback
                        .save(state.partition(), verification.pricing.weights());
                }
                let rows = at.checked_add(1).ok_or(missing)?;
                verification.inverse.count_as(route::Extent::Leading(rows));
                let reweighed = verification.pricing.reweigh(
                    at..rows,
                    verification.inverse,
                    verification.workspace,
                    floor,
                );
                verification.inverse.count_as(route::Extent::Whole);
                owed = owed.plus(iteration::Work::refactor(rows)).plus(reweighed?);
            }
            Ok(owed)
        }
    }
}

use std::sync::atomic::AtomicBool;

use crate::dual::{
    inverse, iteration, pivot, pricing, pricing_weight, recompute, trace, trust, workspace,
};
use crate::engine::settings;
use crate::factor::policy;
use crate::state::{domain, primal};
use crate::{basis, counter, cut, index, invariant, outcome, scale, state, tolerance};

// Everything keyed by basis position: the factored basis, the vectors solved against it, the
// steepest-edge weights, the from-scratch recomputation that keeps x, y and d honest, how far
// they can be trusted without it, and the last basis that factorised cleanly to go back to. They
// change together on every basis change and every refactorisation.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Basis {
    inverse: inverse::Inverse,
    workspace: workspace::Workspace,
    pricing: pricing::Pricing,
    recompute: recompute::Recompute,
    fallback: fallback::Fallback,
    trust: trust::Trust,
    tolerances: tolerance::Tolerances,
    #[cfg(any(test, debug_assertions))]
    audit: trace::Audit,
}

impl Basis {
    pub(crate) fn new(
        scaling: &scale::Scaling,
        tolerances: tolerance::Tolerances,
        factoring: (settings::Hypersparsity, settings::Trigger),
        (devex, chuzr): (settings::Devex, settings::Chuzr),
    ) -> Basis {
        Basis {
            inverse: inverse::Inverse::new(scaling, &tolerances.pivoting, factoring),
            workspace: workspace::Workspace::new(scaling),
            pricing: pricing::Pricing::new((scaling.rows(), scaling.structurals()), devex, chuzr),
            recompute: recompute::Recompute::new(scaling.rows()),
            fallback: fallback::Fallback::Empty,
            trust: trust::Trust::new(tolerances.acceptance.drift),
            tolerances,
            #[cfg(any(test, debug_assertions))]
            audit: trace::Audit::new(scaling.rows()),
        }
    }

    // Back to a held basis, into the buffers already here; the work vectors are scratch.
    pub(crate) fn resume(&mut self, held: &Basis) {
        self.inverse.resume(&held.inverse);
        self.pricing.clone_from(&held.pricing);
        self.fallback.clone_from(&held.fallback);
        self.trust.resume(&held.trust);
        self.tolerances = held.tolerances;
    }

    // An engine rebuilt on fewer rows keeps the old one's factor schedule and pivoting ladder.
    pub(crate) fn carry(&mut self, old: &Basis) {
        self.inverse.carry(&old.inverse);
    }

    pub(crate) fn crossover_snapshot(&self) -> crate::crossover::EngineSnapshot {
        crate::crossover::EngineSnapshot::new(
            self.inverse.route_snapshot(),
            self.pricing.crossover_snapshot(),
        )
    }

    pub(crate) fn restore_crossover(&mut self, snapshot: &crate::crossover::EngineSnapshot) {
        self.inverse.restore_route(snapshot.route());
        self.pricing.restore_crossover(snapshot.pricing());
    }

    #[cfg(test)]
    pub(crate) fn resumes_as(&self, other: &Basis) -> bool {
        self.inverse.resumes_as(&other.inverse)
            && (&self.pricing, &self.fallback, self.trust, self.tolerances)
                == (
                    &other.pricing,
                    &other.fallback,
                    other.trust,
                    other.tolerances,
                )
    }

    // The infeasibility list carries over from the last solve: whatever moved x_B since either
    // listed what it moved or made the list stale.
    pub(crate) fn begin(&mut self) {
        self.inverse.begin();
        self.trust.begin();
    }

    pub(crate) fn trust(&self) -> trust::Trust {
        self.trust
    }

    pub(crate) fn mark_unweighed(&mut self) {
        self.pricing.mark_unweighed();
    }

    pub(crate) fn distrust(&mut self) {
        self.trust.distrust();
    }

    pub(crate) fn priced(&mut self) {
        self.trust.priced();
    }

    pub(crate) fn workspace(&self) -> &workspace::Workspace {
        &self.workspace
    }

    pub(crate) fn workspace_mut(&mut self) -> &mut workspace::Workspace {
        &mut self.workspace
    }

    pub(crate) fn pricing(&self) -> &pricing::Pricing {
        &self.pricing
    }

    #[cfg(test)]
    pub(crate) fn pricing_mut(&mut self) -> &mut pricing::Pricing {
        &mut self.pricing
    }

    pub(crate) fn tolerances(&self) -> tolerance::Tolerances {
        self.tolerances
    }

    pub(crate) fn feasible(
        &mut self,
        state: &state::State,
        allowance: domain::Allowance,
    ) -> Result<bool, invariant::Error> {
        Ok(self.leaving(state, allowance, |_| false)?.is_none())
    }

    // The rows CHUZR lists were found under another primal tolerance.
    pub(crate) fn relist(&mut self) {
        self.pricing.invalidate();
    }

    // Recalls exact steepest-edge weights and bars adaptive Devex switches during strict recovery.
    pub(crate) fn recall_devex(&mut self) {
        self.pricing.recall_for_recovery();
    }

    pub(crate) fn mismatched(&mut self) -> inverse::Escalation {
        self.inverse.mismatched()
    }

    pub(crate) fn inverse(&self) -> &inverse::Inverse {
        &self.inverse
    }

    pub(crate) fn inverse_mut(&mut self) -> &mut inverse::Inverse {
        &mut self.inverse
    }

    pub(crate) fn pivoting(&mut self) -> pivoting::Pivoting<'_> {
        pivoting::Pivoting::new(
            &mut self.inverse,
            &mut self.workspace,
            &mut self.pricing,
            &mut self.fallback,
            &mut self.trust,
            self.tolerances.pricing,
        )
    }

    pub(crate) fn clear_shortlist(&mut self) {
        self.pricing.clear_shortlist();
    }

    pub(crate) fn leaving(
        &mut self,
        state: &state::State,
        allowance: domain::Allowance,
        excluded: impl Fn(index::Position) -> bool,
    ) -> Result<Option<pivot::Leaving>, invariant::Error> {
        self.pricing.choose(state, allowance, excluded)
    }

    pub(crate) fn refactor(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        reason: Option<policy::Reason>,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<iteration::Work>, invariant::Error> {
        self.trust.distrust();

        self.verification()
            .refactor(state, scaling, counters, reason, cancel)
    }

    pub(crate) fn refactor_start(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<iteration::Work>, invariant::Error> {
        if self.pricing.weights().provenance() == pricing_weight::Provenance::Unweighed {
            self.trust.distrust();
            self.verification()
                .start_unweighed(state, scaling, counters, cancel)
        } else {
            self.refactor(state, scaling, counters, None, cancel)
        }
    }

    pub(crate) fn load(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        carried: Option<&basis::Carried>,
    ) -> Result<iteration::Work, invariant::Error> {
        self.trust.distrust();

        self.verification().load(state, scaling, counters, carried)
    }

    // A row appended to the model, whose logical takes a new basic position. An unfactored
    // basis is still the slack basis, whose weights are exactly 1; its first solve factorises
    // it, as it does when the refactorisation here fails.
    pub(crate) fn append(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
    ) -> Result<iteration::Work, invariant::Error> {
        let factored = self.inverse.status() == inverse::Status::Factored;
        self.inverse.grow(scaling);
        self.workspace = workspace::Workspace::new(scaling);
        self.recompute.grow(scaling.rows());
        #[cfg(any(test, debug_assertions))]
        {
            self.audit = trace::Audit::new(scaling.rows());
        }
        let position = self.pricing.append(1.0);
        if !factored {
            return Ok(iteration::Work::NONE);
        }

        self.trust.distrust();
        self.verification().cut(state, scaling, counters, position)
    }

    // A batch of `count` rows with `nonzeros` entries appended to the model, whose logicals take
    // new basic positions after every other: one refactorisation and those positions' exact
    // weights, and the batch's passes over its entries. The weights already there stay valid,
    // since B⁻¹ keeps every old row when the new logicals are basic. Under `Charge::Rows` it owes
    // what `append` on each row in turn would: nothing on an unfactored basis, and no passes.
    pub(crate) fn extend(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        (count, nonzeros): (u32, u64),
        charge: cut::Charge,
    ) -> Result<iteration::Work, invariant::Error> {
        let passes = match charge {
            cut::Charge::Batch => iteration::Work::entries(nonzeros),
            cut::Charge::Rows => iteration::Work::NONE,
        };
        let factored = self.inverse.status() == inverse::Status::Factored;
        self.inverse.grow(scaling);
        self.workspace = workspace::Workspace::new(scaling);
        self.recompute.grow(scaling.rows());
        #[cfg(any(test, debug_assertions))]
        {
            self.audit = trace::Audit::new(scaling.rows());
        }
        let positions: Vec<index::Position> =
            (0..count).map(|_| self.pricing.append(1.0)).collect();
        let (Some(&first), true) = (positions.first(), factored) else {
            return Ok(passes);
        };

        self.trust.distrust();
        let mut verification = self.verification();
        let owed = match charge {
            cut::Charge::Batch => verification.cuts(state, scaling, counters, first, count)?,
            cut::Charge::Rows => {
                verification.cuts_as_rows(state, scaling, counters, first, count)?
            }
        };
        Ok(owed.plus(passes))
    }

    // x_B in line with the nonbasics again. While the state has recorded every move since x_B
    // last was, one solve over the net-moved nonbasics updates it and lists the rows it changed,
    // and basics whose own boxes changed are listed without an FTRAN; otherwise x_B is recomputed
    // and every row is looked at again.
    pub(crate) fn primal(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<(), invariant::Error> {
        if state.moved().tracking() != primal::Tracking::Tracked {
            self.pricing.invalidate();
            return self.recompute.primal(&mut self.inverse, scaling, state);
        }
        if state.moved().is_empty() {
            return Ok(());
        }

        if state.moved().has_nonbasics() {
            self.workspace
                .ftran_moved(&mut self.inverse, scaling, state)?;
            state.placement().follow(self.workspace.flip())?;
            self.pricing.touch(&[self.workspace.flip()])?;
        }
        self.pricing.touch_moved(state)?;
        self.trust.updated();
        state.settle_moved();
        Ok(())
    }

    // Restores altered working costs back to true costs incrementally when no basic cost was
    // altered, leaving y bit-for-bit identical and recomputing each altered nonbasic's reduced
    // cost directly from y; falls back to full `reprice` if any altered variable is basic or any
    // value is not finite.
    pub(crate) fn restore_carried(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<Restored, invariant::Error> {
        if self.inverse.status() != inverse::Status::Factored {
            return Ok(Restored::Fallback);
        }

        self.recompute
            .restore_carried(state, scaling, self.tolerances.feasibility.dual)
    }

    // y and d under the working costs, with every nonbasic their sign leaves dual infeasible
    // flipped to the bound it selects; x_B follows the flips at the next update.
    pub(crate) fn reprice(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<(), invariant::Error> {
        self.recompute
            .reprice(&mut self.inverse, scaling, state, &self.tolerances)
    }

    // The sampled solve-error test, which a factor that passed one and has not changed since
    // passes without solving.
    pub(crate) fn test_factor(
        &mut self,
        state: &state::State,
        scaling: &scale::Scaling,
    ) -> Result<recompute::Residual, invariant::Error> {
        self.recompute.solve_error(
            &mut self.inverse,
            scaling,
            state,
            self.tolerances.acceptance.solve_error,
        )
    }

    #[cfg(any(test, debug_assertions))]
    pub(crate) fn audit(
        &mut self,
        state: &state::State,
        scaling: &scale::Scaling,
    ) -> Result<(), invariant::Error> {
        self.audit.carried(
            &mut self.inverse,
            &mut self.recompute,
            scaling,
            state,
            &self.tolerances,
        )
    }

    pub(crate) fn rebuild(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        budget: &mut iteration::Budget,
        reason: policy::Reason,
        cancel: Option<&AtomicBool>,
    ) -> Result<Verified, invariant::Error> {
        counters.rebuilds.rebuilt(reason);

        self.verify(state, scaling, counters, budget, reason, cancel)
    }

    pub(crate) fn verify(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        budget: &mut iteration::Budget,
        reason: policy::Reason,
        cancel: Option<&AtomicBool>,
    ) -> Result<Verified, invariant::Error> {
        let verified = self
            .verification()
            .verify(state, scaling, counters, budget, reason, cancel)?;

        self.trust.verified(verified);
        Ok(verified)
    }

    // Dual-only re-verification right after a clean full check on this factor and restoring true
    // costs: skips recomputing x and its residual when no nonbasic flips.
    pub(crate) fn verify_duals(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        budget: &mut iteration::Budget,
        reason: policy::Reason,
        cancel: Option<&AtomicBool>,
    ) -> Result<Verified, invariant::Error> {
        let verified = self
            .verification()
            .verify_duals(state, scaling, counters, budget, reason, cancel)?;

        self.trust.verified(verified);
        Ok(verified)
    }

    // The work done since the last call: the factor's solves and factorisations, PRICE, CHUZR
    // and the recomputations.
    pub(crate) fn take_touched(&mut self) -> counter::Touched {
        counter::Touched {
            price: self.workspace.take_priced(),
            chuzr: self.pricing.take_examined(),
            recomputed: self.recompute.take_passed(),
            ..self.inverse.take_touched()
        }
    }

    // The diagnostics the factor and pricing recorded since the last call.
    pub(crate) fn drain_into(&mut self, diagnostics: &mut counter::Diagnostics) {
        self.inverse.drain_into(diagnostics);
        self.pricing.drain_into(diagnostics);
    }

    // The exact weights of the positions the sample picks after pivot number `pivots`, while the
    // factor is current.
    pub(crate) fn sample(
        &mut self,
        sample: &mut trace::Sample,
        pivots: u64,
    ) -> Result<(), invariant::Error> {
        if self.inverse.status() != inverse::Status::Factored {
            return Ok(());
        }
        sample.measure(&mut self.inverse, self.pricing.weights().values(), pivots)
    }

    #[cfg(test)]
    pub(crate) fn reweigh_slot(&mut self, slot: u32) -> Result<iteration::Work, invariant::Error> {
        self.pricing.reweigh(
            slot..slot.saturating_add(1),
            &mut self.inverse,
            &mut self.workspace,
            self.tolerances.pricing.dse_weight_floor,
        )
    }

    fn verification(&mut self) -> verification::Verification<'_> {
        verification::Verification::new(
            &mut self.inverse,
            &mut self.workspace,
            &mut self.pricing,
            &mut self.recompute,
            &mut self.fallback,
            self.trust.check(),
            self.tolerances,
        )
    }
}

// What a rebuild found: an iterate to carry on from, recomputed on a basis that may have moved or
// carried across a fresh factor of the same basis, or the numerical trouble that ends the solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verified {
    Trusted(Moved),
    Carried,
    Trouble(outcome::Trouble),
    Cancelled,
}

// How a rebuild changed the basis other than by a pivot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Moved {
    // Checked on the factor as it stood.
    Kept,
    // Refactorised, the basis as it was.
    Refactored,
    // Refactorised singular, and repaired with logicals in place of the dependent columns.
    Repaired,
    // Back at the last clean basis, which the change it names led away from.
    Backtracked(pivot::Change),
}

impl Moved {
    pub(crate) fn then(self, later: Moved) -> Moved {
        match (self, later) {
            (Moved::Backtracked(change), _) | (_, Moved::Backtracked(change)) => {
                Moved::Backtracked(change)
            }
            (Moved::Repaired, _) | (_, Moved::Repaired) => Moved::Repaired,
            (Moved::Refactored, _) | (_, Moved::Refactored) => Moved::Refactored,
            (Moved::Kept, Moved::Kept) => Moved::Kept,
        }
    }
}

// Whether altered working costs were restored incrementally on the carried iterate, or must fall
// back to a full from-scratch reprice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Restored {
    Carried,
    Fallback,
}
