//! Lexical RAII rollback guard for infallible local probes on a [`trail::Trail`].

use crate::kernel::trail;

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

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{builder, column, objective};

    use super::TrailScope;
    use crate::kernel::{model, trail};

    fn two_var_trail() -> trail::Trail {
        let mut b = builder::Builder::new();
        let _x = b
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        let _y = b
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        b.add_level(
            objective::Sense::Minimize,
            [],
            0,
            objective::HoldRule::Exact,
        )
        .unwrap();
        let prob = b.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();
        trail::Trail::from_model(&km)
    }

    #[test]
    fn trail_scope_rolls_back_on_drop_and_early_return() {
        let mut tr = two_var_trail();
        let x = column::Id::new(0);
        let y = column::Id::new(1);

        let probe = |t: &mut trail::Trail| -> Result<(), &'static str> {
            let mut scope = TrailScope::new(t);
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
            let mut outer = TrailScope::new(&mut tr);
            assert_eq!(
                outer
                    .push_decision(trail::Literal::lower(x, 5))
                    .expect("outer push"),
                trail::TightenOutcome::Tightened
            );
            {
                let mut inner = TrailScope::new(&mut outer);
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
}
