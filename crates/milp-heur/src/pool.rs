//! Deterministic bounded pool of verified primal solutions supporting
//! large-neighborhood heuristics (`Crossover`, `Dins`, `LocalBranching`,
//! `Proximity`, and `Polish`).
//!
//! Entries are ranked by the active level's objective, then lexicographically over all levels, and
//! tie-broken by monotonic insertion sequence so multi-incumbent mating pairs
//! stay bit-for-bit reproducible across parallel and sequential runs.

use milp_core::problem::column;
use milp_exact::number;
use milp_model::kernel::model;

use crate as heur;
use crate::verify;

/// Rank of a point, lower first: its objective on the active level, then on every level in order.
///
/// Points on a level above exact holds agree on the earlier levels, so this is their lexicographic
/// order. Above a tolerant hold they differ there, and what they use of the tolerance only breaks
/// ties.
pub(crate) type Rank = (number::Rational, Vec<number::Rational>);

/// Ranks `candidate`, whose objective is the active level's.
pub(crate) fn rank(km: &model::Model, candidate: &heur::PrimalCandidate) -> Rank {
    (
        candidate.objective.clone(),
        verify::evaluate_all_objectives(km, &candidate.values),
    )
}

/// Entry stored in [`CandidatePool`] pairing exact values, active-level objective, and all-level rank.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoolEntry {
    /// Exact primal candidate values and active-level objective.
    pub candidate: heur::PrimalCandidate,
    /// Full lexicographic objective vector across all active model levels.
    pub rank_objectives: Vec<number::Rational>,
    /// Monotonic deterministic sequence number at insertion.
    pub sequence: u64,
}

impl PoolEntry {
    pub(crate) fn rank(&self) -> Rank {
        (
            self.candidate.objective.clone(),
            self.rank_objectives.clone(),
        )
    }

    fn cmp_rank(&self, other: &Self) -> std::cmp::Ordering {
        self.candidate
            .objective
            .cmp(&other.candidate.objective)
            .then_with(|| self.rank_objectives.cmp(&other.rank_objectives))
            .then_with(|| self.sequence.cmp(&other.sequence))
    }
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

    /// Inserts `candidate`, whose objective must be the active level's, with its objectives on all
    /// levels of `km`, deduplicating identical solutions deterministically. Returns `true` when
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
        self.entries.sort_by(PoolEntry::cmp_rank);

        if self.entries.len() > self.max_entries {
            let trimmed_seq = self.entries.get(self.max_entries).map(|e| e.sequence);
            self.entries.truncate(self.max_entries);

            trimmed_seq != Some(sequence)
        } else {
            true
        }
    }

    /// Returns the best pool entry on the active level, if present.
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

    use crate as heur;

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

    // On the second level (minimize -x1) the pool is offered points that use 0, 0, 1 and 2 of a
    // tolerance on the first level.
    #[test]
    fn the_active_level_ranks_before_what_a_point_uses_of_a_held_tolerance() {
        let mut pb = builder::Builder::new();
        let x0 = pb.add_integer(0_i64, 3_i64).expect("x0");
        let x1 = pb.add_integer(0_i64, 10_i64).expect("x1");
        let min = objective::Sense::Minimize;
        let hold = objective::HoldRule::absolute_i128(3).expect("hold");
        pb.add_level(min, vec![(x0, 1)], 0_i64, hold).expect("held");
        pb.add_level(min, vec![(x1, -1)], 0_i64, objective::HoldRule::Exact)
            .expect("active");
        let km = model::Model::from_problem(&pb.build().expect("problem")).expect("valid model");

        let ranked = |max_entries| {
            let mut pool = super::CandidatePool::new(max_entries);
            for (v0, v1) in [(0, 4), (0, 3), (2, 9), (1, 9)] {
                let candidate = heur::PrimalCandidate {
                    objective: number::Rational::from(-v1),
                    ..candidate(v0, v1, heur::RuleFamily::Rounding)
                };
                let _ = pool.insert(&km, candidate);
            }
            pool.entries()
                .iter()
                .map(|e| e.candidate.values.clone())
                .collect::<Vec<_>>()
        };
        let points = |points: &[(i64, i64)]| {
            points
                .iter()
                .map(|&(v0, v1)| vec![number::Rational::from(v0), number::Rational::from(v1)])
                .collect::<Vec<_>>()
        };
        assert_eq!(ranked(8), points(&[(1, 9), (2, 9), (0, 4), (0, 3)]));
        assert_eq!(ranked(2), points(&[(1, 9), (2, 9)]));
    }
}
