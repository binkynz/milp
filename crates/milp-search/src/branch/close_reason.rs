//! Counts of why tree nodes and strong-branching probe arms closed (telemetry only).

/// Why a tree node or probe arm needs no further search.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CloseReason {
    /// Propagation or replayed bounds emptied the box before any LP ran.
    Propagated,
    /// The relaxation is infeasible, by a verified Farkas ray.
    Infeasible,
    /// The dual simplex stopped at a bound above the cutoff.
    Cutoff,
    /// The relaxation ran to an optimum whose verified bound the incumbent dominates.
    OptimalDominated,
    /// The relaxation optimum was integral, accepted or not, and left nothing to branch on.
    Integral,
    /// Another deduction after the LP closed it: reduced-cost fixing, probing both arms, a lazy
    /// or strict re-solve, or an earlier bound of an unsolved relaxation.
    Deduced,
}

/// Number of closures under each [`CloseReason`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CloseTally {
    /// Closures under [`CloseReason::Propagated`].
    pub propagated: u64,
    /// Closures under [`CloseReason::Infeasible`].
    pub infeasible: u64,
    /// Closures under [`CloseReason::Cutoff`].
    pub cutoff: u64,
    /// Closures under [`CloseReason::OptimalDominated`].
    pub optimal_dominated: u64,
    /// Closures under [`CloseReason::Integral`].
    pub integral: u64,
    /// Closures under [`CloseReason::Deduced`].
    pub deduced: u64,
}

impl CloseTally {
    /// Counts one closure under `reason`.
    pub(crate) const fn record(&mut self, reason: CloseReason) {
        let slot = match reason {
            CloseReason::Propagated => &mut self.propagated,
            CloseReason::Infeasible => &mut self.infeasible,
            CloseReason::Cutoff => &mut self.cutoff,
            CloseReason::OptimalDominated => &mut self.optimal_dominated,
            CloseReason::Integral => &mut self.integral,
            CloseReason::Deduced => &mut self.deduced,
        };
        *slot = slot.saturating_add(1);
    }

    /// Adds the closures counted in `other`.
    const fn merge(&mut self, other: &Self) {
        self.propagated = self.propagated.saturating_add(other.propagated);
        self.infeasible = self.infeasible.saturating_add(other.infeasible);
        self.cutoff = self.cutoff.saturating_add(other.cutoff);
        self.optimal_dominated = self
            .optimal_dominated
            .saturating_add(other.optimal_dominated);
        self.integral = self.integral.saturating_add(other.integral);
        self.deduced = self.deduced.saturating_add(other.deduced);
    }

    /// Closures under every reason together.
    #[must_use]
    pub const fn total(&self) -> u64 {
        self.propagated
            .saturating_add(self.infeasible)
            .saturating_add(self.cutoff)
            .saturating_add(self.optimal_dominated)
            .saturating_add(self.integral)
            .saturating_add(self.deduced)
    }
}

/// Closures of the tree search, from its first epoch on: the root stage, sub-MIPs and tie passes
/// are not counted.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CloseCounts {
    /// Tree nodes that closed without children.
    pub nodes: CloseTally,
    /// Strong-branching arms an LP probe closed, once per probe and not per cache hit.
    pub probe_arms: CloseTally,
}

impl CloseCounts {
    /// Adds the closures counted in `other`.
    pub(crate) const fn merge(&mut self, other: &Self) {
        self.nodes.merge(&other.nodes);
        self.probe_arms.merge(&other.probe_arms);
    }
}

#[cfg(test)]
mod tests {
    use crate::branch::close_reason;

    #[test]
    fn every_reason_counts_in_its_own_slot_and_merges_by_sum() {
        let reasons = [
            close_reason::CloseReason::Propagated,
            close_reason::CloseReason::Infeasible,
            close_reason::CloseReason::Cutoff,
            close_reason::CloseReason::OptimalDominated,
            close_reason::CloseReason::Integral,
            close_reason::CloseReason::Deduced,
        ];
        let mut counts = close_reason::CloseCounts::default();
        for (reason, times) in reasons.into_iter().zip(1_u64..) {
            for _ in 0..times {
                counts.nodes.record(reason);
            }
        }
        counts.probe_arms.record(close_reason::CloseReason::Cutoff);
        let mut sum = counts;
        sum.merge(&counts);
        let nodes = sum.nodes;
        assert_eq!(
            [
                nodes.propagated,
                nodes.infeasible,
                nodes.cutoff,
                nodes.optimal_dominated,
                nodes.integral,
                nodes.deduced,
            ],
            [2, 4, 6, 8, 10, 12]
        );
        assert_eq!(nodes.total(), 42);
        assert_eq!((sum.probe_arms.cutoff, sum.probe_arms.total()), (2, 2));
    }
}
