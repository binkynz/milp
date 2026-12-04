//! Starting-point inward mapping and completion helper shared by post-member polish passes.

use std::sync::Arc;

use milp_core::control::{tally, work};
use milp_core::model::{level, row};
use milp_core::space::shared::Shared as _;
use milp_core::space::{self, acceptor, point, solution};

use crate::heur::{completion, improvement};
use crate::member::share;
use crate::state;

/// Target level, row limits, witness value, and entry cap for [`Start::point`].
#[derive(Clone, Copy, Debug)]
pub struct PointRequest<'a> {
    /// Active level identifier.
    pub level: level::Id,
    /// Held row limits in the order levels were held.
    pub limited: &'a [(row::Id, i128)],
    /// Integral witness objective value at `level`, if known.
    pub witness: Option<i128>,
    /// Maximum entries completion may read (`u64::MAX` when uncapped).
    pub cap: u64,
}

/// Completion accounting passed to [`Start::idle`] when a polish pass cannot start.
#[derive(Clone, Copy, Debug)]
pub struct IdleCompletion {
    /// Whether the completion ran fresh or reused a cached result.
    pub source: work::Source,
    /// Entries read by the completion.
    pub touched: u64,
    /// Entries spent preparing the completion layout part.
    pub prepared: u64,
}

/// Maps and completes an incumbent or rival solution into a polish pass's formed problem.
#[derive(Clone, Copy, Debug)]
pub struct Start;

impl Start {
    // A completion reads at most this many times the problem's entries.
    const READINGS: u64 = 8;

    /// Span label recorded when a completed point is rejected by a pass's own start check.
    pub const REFUSED: &'static str = "refused";

    /// Maps `from` into `layout`'s inner columns and completes it, reusing cached completions in `share`.
    pub fn point<A: acceptor::Acceptor + space::Space>(
        share: &mut share::Share,
        layout: &Arc<improvement::Layout>,
        acceptor: &A,
        from: &solution::Solution<A::Witness>,
        request: PointRequest<'_>,
    ) -> (completion::Completed, work::Source) {
        let Some(inward) = acceptor.exact_inward(from.point().clone()) else {
            return (
                completion::Completed::new(None, 0, completion::Ended::Foreign),
                work::Source::Unread,
            );
        };
        let nonzeros: usize = layout
            .problem()
            .rows()
            .iter()
            .map(|(_, row)| row.terms().len())
            .sum();
        let limit = u64::try_from(nonzeros)
            .unwrap_or(u64::MAX)
            .saturating_mul(Self::READINGS)
            .min(request.cap);

        let asked = share::Asked::new(
            request.level,
            request.limited,
            inward,
            request.witness,
            limit,
        );
        if let Some(kept) = share.completed(layout, &asked) {
            return (kept, work::Source::Kept);
        }
        let part = share.part(layout);
        let completed = completion::Completion::new(layout, &part, request.level, request.limited)
            .run(asked.inward(), request.witness, limit);
        share.complete(layout, asked, completed.clone());

        (completed, work::Source::Ran)
    }

    /// Maps and completes `from` (or `state`'s incumbent when `from` is `None`) at `state`'s active level.
    pub fn of<A, D>(
        state: &state::MipState<D>,
        share: &mut share::Share,
        layout: &Arc<improvement::Layout>,
        acceptor: &A,
        limited: &[(row::Id, i128)],
        from: Option<&solution::Solution<A::Witness>>,
        cap: u64,
    ) -> Option<(completion::Completed, work::Source)>
    where
        A: acceptor::Acceptor + space::Space,
        D: state::Domain<Witness = A::Witness>,
    {
        let from = from.or_else(|| state.incumbent().map(|incumbent| incumbent.solution()))?;
        let level = state.level().id();
        let domain = state.domain();
        let witness = domain
            .rank(from.proof().witness(), level)
            .and_then(|rank| domain.value(&rank).integral());

        Some(Start::point(
            share,
            layout,
            acceptor,
            from,
            PointRequest {
                level,
                limited,
                witness,
                cap,
            },
        ))
    }

    /// Records the start disposition (`refused` or completion end name) on the current tracing span.
    pub fn note<T>(
        completed: Option<&completion::Completed>,
        checked: Option<&point::Point>,
        began: Option<&T>,
    ) {
        let name = match (checked, began) {
            (Some(_), None) => Some(Start::REFUSED),
            (Some(_), Some(_)) | (None, _) => completed.map(|completed| completed.ended().name()),
        };
        if let Some(name) = name {
            tracing::Span::current().record("start", name);
        }
    }

    /// Charges and records completion work for a pass that did not begin after completion finished.
    pub fn idle<D: state::Domain>(
        state: &mut state::MipState<D>,
        weights: work::Weights,
        completion: IdleCompletion,
    ) -> work::Units {
        let (touched, fixed) = weights.completion(completion.source, completion.touched);
        if touched == 0 && fixed.get() == 0 {
            return work::Units::new(0);
        }
        let span = tracing::Span::current();
        span.record("touched", touched);
        span.record("kept", false);
        let read = weights.polish(touched).add(fixed);
        milp_core::space::shared::Shared::count(
            state,
            tally::Tally::polished(touched)
                .add(tally::Tally::priced(tally::Priced::completion(
                    completion.source,
                )))
                .add(tally::Tally::apart(tally::Apart::completion(
                    completion.source,
                    completion.prepared,
                )))
                .add(tally::Tally::improved(read)),
        );

        read
    }
}
