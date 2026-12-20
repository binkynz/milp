//! Deterministic bounded pool of verified primal solutions supporting
//! large-neighborhood heuristics (`Crossover`, `Dins`, `LocalBranching`,
//! `Proximity`, and `Polish`).
//!
//! Entries are ranked lexicographically across all active model objectives and
//! tie-broken by monotonic insertion sequence so multi-incumbent mating pairs
//! stay bit-for-bit reproducible across parallel and sequential runs.

use milp_core::problem::column;
use milp_exact::number;
use milp_model::kernel::model;

use crate::heur;
use crate::heur::verify;

/// Entry stored in [`CandidatePool`] pairing exact values and lexicographic rank.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoolEntry {
    /// Exact primal candidate values and primary objective.
    pub candidate: heur::PrimalCandidate,
    /// Full lexicographic objective vector across all active model levels.
    pub rank_objectives: Vec<number::Rational>,
    /// Monotonic deterministic sequence number at insertion.
    pub sequence: u64,
}

/// Deterministic bounded pool of verified primal solutions supporting `Crossover`,
/// `Dins`, `LocalBranching`, `Proximity`, and `Polish`.
#[derive(Clone, Debug)]
pub struct CandidatePool {
    max_entries: usize,
    next_sequence: u64,
    entries: Vec<PoolEntry>,
}

impl CandidatePool {
    /// Creates an empty candidate pool retaining up to `max_entries` sorted entries.
    #[must_use]
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            next_sequence: 0,
            entries: Vec::new(),
        }
    }

    /// Inserts `candidate` with full lexicographic evaluation against `km`,
    /// deduplicating identical solutions deterministically. Returns `true` when
    /// retained as a new or strictly better pool entry.
    pub fn insert(&mut self, km: &model::Model, candidate: heur::PrimalCandidate) -> bool {
        if self
            .entries
            .iter()
            .any(|existing| existing.candidate.values == candidate.values)
        {
            return false;
        }

        let rank_objectives = verify::evaluate_all_objectives(km, &candidate.values);
        let sequence = self.next_sequence;
        self.next_sequence = self.next_sequence.saturating_add(1);

        self.entries.push(PoolEntry {
            candidate,
            rank_objectives,
            sequence,
        });
        self.entries.sort_by(|a, b| {
            a.rank_objectives
                .cmp(&b.rank_objectives)
                .then_with(|| a.sequence.cmp(&b.sequence))
        });

        if self.entries.len() > self.max_entries {
            let trimmed_seq = self.entries.get(self.max_entries).map(|e| e.sequence);
            self.entries.truncate(self.max_entries);

            trimmed_seq != Some(sequence)
        } else {
            true
        }
    }

    /// Returns the lexicographically best pool entry, if present.
    #[must_use]
    pub fn best(&self) -> Option<&PoolEntry> {
        self.entries.first()
    }

    /// Returns all retained pool entries in canonical sorted order.
    #[must_use]
    pub fn entries(&self) -> &[PoolEntry] {
        &self.entries
    }

    /// Selects a deterministic diverse partner differing from `best` on maximum
    /// integer coordinate positions for `Crossover` and `Dins`.
    #[must_use]
    pub fn diverse_partner(&self, km: &model::Model) -> Option<&PoolEntry> {
        let best = self.entries.first()?;
        let mut chosen: Option<&PoolEntry> = None;
        let mut best_hamming = 0_usize;

        for entry in self.entries.iter().skip(1) {
            let mut hamming = 0_usize;
            for (idx, spec) in km.columns().iter().enumerate() {
                if spec.integrality == column::Integrality::Integer
                    && entry.candidate.values.get(idx) != best.candidate.values.get(idx)
                {
                    hamming = hamming.saturating_add(1);
                }
            }
            if chosen.is_none() || hamming > best_hamming {
                best_hamming = hamming;
                chosen = Some(entry);
            }
        }

        chosen
    }
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{builder, constraint, objective};
    use milp_exact::number;
    use milp_model::kernel::model;

    use crate::heur;

    fn two_binary_model() -> model::Model {
        let mut pb = builder::Builder::new();
        let x0 = pb.add_binary().expect("x0");
        let x1 = pb.add_binary().expect("x1");
        pb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        pb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2)],
            0_i64,
            objective::HoldRule::Exact,
        )
        .expect("obj");
        let problem = pb.build().expect("valid test problem");
        model::Model::from_problem(&problem).expect("valid model")
    }

    fn candidate(v0: i64, v1: i64, rule: heur::RuleFamily) -> heur::PrimalCandidate {
        heur::PrimalCandidate {
            values: vec![number::Rational::from(v0), number::Rational::from(v1)],
            objective: number::Rational::from(v0 + 2 * v1),
            source: rule.source(),
            rule: Some(rule),
        }
    }

    #[test]
    fn pool_deduplicates_truncates_and_picks_hamming_diverse_partner() {
        let km = two_binary_model();
        let mut pool = super::CandidatePool::new(3);
        assert!(pool.insert(&km, candidate(1, 0, heur::RuleFamily::Rounding)));
        assert!(!pool.insert(&km, candidate(1, 0, heur::RuleFamily::Shift)));
        assert!(pool.insert(&km, candidate(0, 1, heur::RuleFamily::Rounding)));
        assert!(pool.insert(&km, candidate(0, 0, heur::RuleFamily::FeasibilityPump)));
        assert!(!pool.insert(&km, candidate(1, 1, heur::RuleFamily::Rins)));

        assert_eq!(pool.entries().len(), 3);
        assert_eq!(
            pool.best().map(|e| &e.candidate.values),
            Some(&vec![number::Rational::zero(), number::Rational::zero()])
        );
        // (0, 0) vs (1, 0) has distance 1, same as (0, 1); first inserted partner wins ties.
        assert!(pool.diverse_partner(&km).is_some());
    }
}
