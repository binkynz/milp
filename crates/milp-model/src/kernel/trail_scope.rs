//! Lexical RAII rollback guard for infallible local probes on a [`trail::Trail`].

use milp_core::clock;

use crate::kernel::{propagation, trail};

/// Lexical RAII rollback guard for infallible local probes on a [`trail::Trail`].
///
/// Automatically rolls the borrowed [`trail::Trail`] back to the captured
/// [`trail::TrailMark`] when dropped (including on early `?` returns) unless
/// [`TrailScope::commit`] is called.
pub struct TrailScope<'a> {
    trail: &'a mut trail::Trail,
    mark: trail::TrailMark,
    committed: bool,
}

impl<'a> TrailScope<'a> {
    /// Captures the current [`trail::TrailMark`] and guards all subsequent mutations.
    #[must_use]
    pub fn new(trail: &'a mut trail::Trail) -> Self {
        let mark = trail.mark();
        Self {
            trail,
            mark,
            committed: false,
        }
    }

    /// Returns the rollback [`trail::TrailMark`] captured when this scope opened.
    #[must_use]
    pub const fn mark(&self) -> trail::TrailMark {
        self.mark
    }

    /// Retains all trail changes made within this scope and consumes the guard.
    pub fn commit(mut self) {
        self.committed = true;
    }

    /// Explicitly rolls back all trail changes made within this scope and consumes the guard.
    pub fn rollback(self) {
        // Dropping `self` with `committed == false` performs the rollback.
    }
}

impl std::ops::Deref for TrailScope<'_> {
    type Target = trail::Trail;

    fn deref(&self) -> &Self::Target {
        self.trail
    }
}

impl std::ops::DerefMut for TrailScope<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.trail
    }
}

impl Drop for TrailScope<'_> {
    fn drop(&mut self) {
        if !self.committed {
            self.trail.rollback_to(self.mark);
        }
    }
}

/// Lexical RAII rollback guard pairing a [`trail::Trail`] with its [`propagation::Propagation`] cache.
///
/// Automatically rolls both back to their captured marks when dropped (including on early `?`
/// returns) unless [`PropagationScope::commit`] is called. Callers holding a [`clock::DetClock`]
/// should prefer [`PropagationScope::rollback_and_record`] so rollback maintenance work is
/// charged immediately instead of remaining pending.
pub struct PropagationScope<'a> {
    trail: &'a mut trail::Trail,
    prop: &'a mut propagation::Propagation,
    mark: trail::TrailMark,
    prop_mark: propagation::Checkpoint,
    committed: bool,
}

impl<'a> PropagationScope<'a> {
    /// Captures the current [`trail::TrailMark`] and [`propagation::Checkpoint`] and guards all
    /// subsequent mutations to both.
    #[must_use]
    pub fn new(trail: &'a mut trail::Trail, prop: &'a mut propagation::Propagation) -> Self {
        let mark = trail.mark();
        let prop_mark = prop.mark();
        Self {
            trail,
            prop,
            mark,
            prop_mark,
            committed: false,
        }
    }

    /// Returns the rollback [`trail::TrailMark`] captured when this scope opened.
    #[must_use]
    pub const fn mark(&self) -> trail::TrailMark {
        self.mark
    }

    /// Returns the rollback [`propagation::Checkpoint`] captured when this scope opened.
    #[must_use]
    pub const fn prop_mark(&self) -> propagation::Checkpoint {
        self.prop_mark
    }

    /// Returns a shared reference to the guarded [`trail::Trail`].
    #[must_use]
    pub const fn trail(&self) -> &trail::Trail {
        self.trail
    }

    /// Returns a mutable reference to the guarded [`trail::Trail`].
    #[must_use]
    pub const fn trail_mut(&mut self) -> &mut trail::Trail {
        self.trail
    }

    /// Borrows both guarded components simultaneously for propagation or nested scoping.
    #[must_use]
    pub const fn parts(&mut self) -> (&mut trail::Trail, &mut propagation::Propagation) {
        (self.trail, self.prop)
    }

    /// Retains all trail and propagation changes made within this scope and consumes the guard.
    pub fn commit(mut self) {
        self.committed = true;
    }

    /// Explicitly rolls back both trail and propagation changes and consumes the guard.
    pub fn rollback(self) {
        // Dropping `self` with `committed == false` performs the paired rollback.
    }

    /// Rolls back both trail and propagation changes and drains pending propagation rollback work
    /// onto `clock` so maintenance cost is never leaked.
    pub fn rollback_and_record(mut self, clock: &mut clock::DetClock) {
        self.committed = true;
        self.trail.rollback_to(self.mark);
        self.prop.rollback_to(self.prop_mark);
        self.prop.record_pending_work(clock);
    }
}

impl Drop for PropagationScope<'_> {
    fn drop(&mut self) {
        if !self.committed {
            self.trail.rollback_to(self.mark);
            self.prop.rollback_to(self.prop_mark);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::problem::{builder, column, constraint, objective};
    use milp_core::{clock, domain};

    use crate::kernel::{model, propagation, structure, trail};

    fn two_var_model() -> (Arc<model::Model>, objective::LevelId) {
        let mut b = builder::Builder::new();
        let x = b
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        let y = b
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        b.add_linear_domain(
            vec![(x, 1), (y, 1)],
            domain::Range::AtLeast(10),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        let lvl = b
            .add_level(
                objective::Sense::Minimize,
                [],
                0,
                objective::HoldRule::Exact,
            )
            .unwrap();
        let prob = b.build().unwrap();
        (Arc::new(model::Model::from_problem(&prob).unwrap()), lvl)
    }

    fn two_var_trail() -> trail::Trail {
        let (km, _) = two_var_model();
        trail::Trail::from_model(&km)
    }

    fn two_var_propagation_fixture() -> (
        trail::Trail,
        propagation::Propagation,
        structure::Structure,
        objective::LevelId,
        clock::DetClock,
    ) {
        let (km, lvl) = two_var_model();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let tr = trail::Trail::from_model(&km);
        let prop = propagation::Propagation::new(km);
        (tr, prop, st, lvl, clk)
    }

    #[test]
    fn trail_scope_rolls_back_on_drop_and_early_return() {
        let mut tr = two_var_trail();
        let x = column::Id::new(0);
        let y = column::Id::new(1);

        let probe = |t: &mut trail::Trail| -> Result<(), &'static str> {
            let mut scope = super::TrailScope::new(t);
            assert_eq!(
                scope
                    .push_decision(trail::Literal::lower(x, 4))
                    .expect("push"),
                trail::TightenOutcome::Tightened
            );
            assert_eq!(
                scope
                    .propagate(trail::Literal::upper(y, 3), trail::TrailReason::Root)
                    .expect("prop"),
                trail::TightenOutcome::Tightened
            );
            assert_eq!(scope.depth(), 1);
            Err("abort probe")
        };

        assert_eq!(probe(&mut tr), Err("abort probe"));
        assert_eq!(tr.depth(), 0);
        assert_eq!(tr.len(), 0);
        assert_eq!(tr.box_of(x).unwrap().lower, domain::Endpoint::Finite(0));
        assert_eq!(tr.box_of(y).unwrap().upper, domain::Endpoint::Finite(10));
    }

    #[test]
    fn trail_scope_commit_retains_changes_and_nested_rollback_restores_outer() {
        let mut tr = two_var_trail();
        let x = column::Id::new(0);
        let y = column::Id::new(1);

        {
            let mut outer = super::TrailScope::new(&mut tr);
            assert_eq!(
                outer
                    .push_decision(trail::Literal::lower(x, 5))
                    .expect("outer push"),
                trail::TightenOutcome::Tightened
            );
            {
                let mut inner = super::TrailScope::new(&mut outer);
                assert_eq!(
                    inner
                        .propagate(trail::Literal::upper(y, 2), trail::TrailReason::Root)
                        .expect("inner prop"),
                    trail::TightenOutcome::Tightened
                );
                inner.rollback();
            }
            assert_eq!(outer.box_of(x).unwrap().lower, domain::Endpoint::Finite(5));
            assert_eq!(outer.box_of(y).unwrap().upper, domain::Endpoint::Finite(10));
            outer.commit();
        }

        assert_eq!(tr.depth(), 1);
        assert_eq!(tr.box_of(x).unwrap().lower, domain::Endpoint::Finite(5));
        assert_eq!(tr.box_of(y).unwrap().upper, domain::Endpoint::Finite(10));
    }

    #[test]
    fn propagation_scope_rolls_back_on_drop_and_early_return() {
        let (mut tr, mut prop, st, lvl, mut clk) = two_var_propagation_fixture();
        let x = column::Id::new(0);
        let y = column::Id::new(1);

        let base_mark = tr.mark();
        let base_prop_mark = prop.mark();

        let probe = |t: &mut trail::Trail,
                     p: &mut propagation::Propagation,
                     c: &mut clock::DetClock|
         -> Result<(), &'static str> {
            let mut scope = super::PropagationScope::new(t, p);
            assert_eq!(scope.mark(), base_mark);
            assert_eq!(scope.prop_mark(), base_prop_mark);
            assert_eq!(
                scope
                    .trail_mut()
                    .push_decision(trail::Literal::upper(x, 3))
                    .expect("push"),
                trail::TightenOutcome::Tightened
            );
            let (tr_ref, prop_ref) = scope.parts();
            let outcome = prop_ref.propagate(tr_ref, &st, lvl, None, c);
            assert_eq!(
                outcome,
                propagation::PropagateOutcome::Consistent { applied: 1 }
            );
            let after_prop_mark = prop_ref.mark();
            assert_ne!(scope.prop_mark(), after_prop_mark);
            assert_eq!(
                scope.trail().box_of(y).unwrap().lower,
                domain::Endpoint::Finite(7)
            );
            Err("abort probe")
        };

        assert_eq!(probe(&mut tr, &mut prop, &mut clk), Err("abort probe"));
        assert_eq!(tr.mark(), base_mark);
        assert_eq!(prop.mark(), base_prop_mark);
        assert_eq!(tr.depth(), 0);
        assert_eq!(tr.len(), 0);
        assert_eq!(tr.box_of(x).unwrap().upper, domain::Endpoint::Finite(10));
        assert_eq!(tr.box_of(y).unwrap().lower, domain::Endpoint::Finite(0));

        // Explicit drop via rollback() restores both trail and propagator.
        {
            let mut scope = super::PropagationScope::new(&mut tr, &mut prop);
            let _ = scope
                .trail_mut()
                .push_decision(trail::Literal::upper(x, 4))
                .expect("push");
            let (tr_ref, prop_ref) = scope.parts();
            let _ = prop_ref.propagate(tr_ref, &st, lvl, None, &mut clk);
            scope.rollback();
        }
        assert_eq!(tr.mark(), base_mark);
        assert_eq!(prop.mark(), base_prop_mark);
        assert_eq!(tr.box_of(x).unwrap().upper, domain::Endpoint::Finite(10));
        assert_eq!(tr.box_of(y).unwrap().lower, domain::Endpoint::Finite(0));
    }

    #[test]
    fn propagation_scope_commit_retains_changes() {
        let (mut tr, mut prop, st, lvl, mut clk) = two_var_propagation_fixture();
        let x = column::Id::new(0);
        let y = column::Id::new(1);

        let before_prop_mark = prop.mark();
        let after_prop_mark = {
            let mut scope = super::PropagationScope::new(&mut tr, &mut prop);
            assert_eq!(
                scope
                    .trail_mut()
                    .push_decision(trail::Literal::upper(x, 2))
                    .expect("push"),
                trail::TightenOutcome::Tightened
            );
            let (tr_ref, prop_ref) = scope.parts();
            let outcome = prop_ref.propagate(tr_ref, &st, lvl, None, &mut clk);
            assert_eq!(
                outcome,
                propagation::PropagateOutcome::Consistent { applied: 1 }
            );
            let committed_prop_mark = prop_ref.mark();
            scope.commit();
            committed_prop_mark
        };

        assert_ne!(after_prop_mark, before_prop_mark);
        assert_eq!(prop.mark(), after_prop_mark);
        assert_eq!(tr.depth(), 1);
        assert_eq!(tr.box_of(x).unwrap().upper, domain::Endpoint::Finite(2));
        assert_eq!(tr.box_of(y).unwrap().lower, domain::Endpoint::Finite(8));
    }

    #[test]
    fn propagation_scope_rollback_and_record_charges_clock_and_restores_both() {
        let (mut tr, mut prop, st, lvl, mut clk) = two_var_propagation_fixture();
        let x = column::Id::new(0);
        let y = column::Id::new(1);

        let base_mark = tr.mark();
        let base_prop_mark = prop.mark();

        let mut scope = super::PropagationScope::new(&mut tr, &mut prop);
        assert_eq!(
            scope
                .trail_mut()
                .push_decision(trail::Literal::upper(x, 1))
                .expect("push"),
            trail::TightenOutcome::Tightened
        );
        let (tr_ref, prop_ref) = scope.parts();
        let outcome = prop_ref.propagate(tr_ref, &st, lvl, None, &mut clk);
        assert_eq!(
            outcome,
            propagation::PropagateOutcome::Consistent { applied: 1 }
        );

        let before_rollback_ticks = clk.spent_sub_ticks();
        let before_rollback_prop_ops = clk.family_count(clock::CounterFamily::Propagation);
        scope.rollback_and_record(&mut clk);

        assert!(clk.spent_sub_ticks() > before_rollback_ticks);
        assert!(clk.family_count(clock::CounterFamily::Propagation) > before_rollback_prop_ops);
        assert_eq!(tr.mark(), base_mark);
        assert_eq!(prop.mark(), base_prop_mark);
        assert_eq!(tr.box_of(x).unwrap().upper, domain::Endpoint::Finite(10));
        assert_eq!(tr.box_of(y).unwrap().lower, domain::Endpoint::Finite(0));

        // Verify rollback drained pending counters instead of leaving them uncharged.
        let after_rollback_ticks = clk.spent_sub_ticks();
        prop.record_pending_work(&mut clk);
        assert_eq!(clk.spent_sub_ticks(), after_rollback_ticks);
    }

    #[test]
    fn propagation_scope_nested_inner_rollback_preserves_outer_state() {
        let (mut tr, mut prop, st, lvl, mut clk) = two_var_propagation_fixture();
        let x = column::Id::new(0);
        let y = column::Id::new(1);

        let outer_prop_mark = {
            let mut outer = super::PropagationScope::new(&mut tr, &mut prop);
            assert_eq!(
                outer
                    .trail_mut()
                    .push_decision(trail::Literal::upper(x, 6))
                    .expect("outer push"),
                trail::TightenOutcome::Tightened
            );
            let (outer_tr, outer_prop) = outer.parts();
            let outer_out = outer_prop.propagate(outer_tr, &st, lvl, None, &mut clk);
            assert_eq!(
                outer_out,
                propagation::PropagateOutcome::Consistent { applied: 1 }
            );
            let outer_synced_mark = outer_prop.mark();

            {
                let (tr_ref, prop_ref) = outer.parts();
                let mut inner = super::PropagationScope::new(tr_ref, prop_ref);
                assert_eq!(inner.prop_mark(), outer_synced_mark);
                assert_eq!(
                    inner
                        .trail_mut()
                        .push_decision(trail::Literal::upper(x, 2))
                        .expect("inner push"),
                    trail::TightenOutcome::Tightened
                );
                let (inner_tr, inner_prop) = inner.parts();
                let inner_out = inner_prop.propagate(inner_tr, &st, lvl, None, &mut clk);
                assert_eq!(
                    inner_out,
                    propagation::PropagateOutcome::Consistent { applied: 1 }
                );
                assert_eq!(
                    inner.trail().box_of(y).unwrap().lower,
                    domain::Endpoint::Finite(8)
                );
                inner.rollback_and_record(&mut clk);
            }

            assert_eq!(outer.trail().depth(), 1);
            assert_eq!(
                outer.trail().box_of(x).unwrap().upper,
                domain::Endpoint::Finite(6)
            );
            assert_eq!(
                outer.trail().box_of(y).unwrap().lower,
                domain::Endpoint::Finite(4)
            );
            let (_, outer_prop) = outer.parts();
            assert_eq!(outer_prop.mark(), outer_synced_mark);
            outer.commit();
            outer_synced_mark
        };

        assert_eq!(tr.depth(), 1);
        assert_eq!(prop.mark(), outer_prop_mark);
        assert_eq!(tr.box_of(x).unwrap().upper, domain::Endpoint::Finite(6));
        assert_eq!(tr.box_of(y).unwrap().lower, domain::Endpoint::Finite(4));
    }
}
