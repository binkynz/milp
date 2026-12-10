//! Reduced-cost bound tightening from verified LP dual gaps paired with deterministic
//! global fixing synchronization across worker epochs.

use std::collections::BTreeMap;

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{self, column, objective};
use milp_core::space::{node as space_node, validity};
use milp_exact::number;

use crate::branch::trail;
use crate::kernel::structure;

const REDUCED_COST_ZERO_TOL: f64 = 1e-7;
const GAP_SAFETY_FRACTION: f64 = 1.0 - 1e-6;
const INTEGER_SAFETY_MARGIN: f64 = 1e-5;

/// Verified reduced-cost or conflict domain fixing propagated across workers via epoch barriers.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GlobalFixing {
    /// Target problem column.
    pub column: column::Id,
    /// Tightened domain side (`Lower` or `Upper`).
    pub side: domain::Side,
    /// Exact integer bound endpoint.
    pub value: i64,
    /// Conservative level-reach and subtree/global validity scope.
    pub validity: validity::Validity,
}

impl GlobalFixing {
    /// Creates a new [`GlobalFixing`].
    #[must_use]
    pub const fn new(
        column: column::Id,
        side: domain::Side,
        value: i64,
        validity: validity::Validity,
    ) -> Self {
        Self {
            column,
            side,
            value,
            validity,
        }
    }
}

/// Synchronized table of global and subtree fixings deduplicated by tighter bound per `(column, side)`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GlobalFixingTable {
    entries: BTreeMap<(column::Id, domain::Side), GlobalFixing>,
}

impl GlobalFixingTable {
    /// Creates an empty fixing table.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Merges incoming fixings deterministically, retaining the tightest global bound per side.
    pub fn merge_fixings(&mut self, incoming: &[GlobalFixing]) -> usize {
        let mut updated = 0_usize;
        for &cand in incoming {
            if cand.validity.region() != validity::Region::Global {
                continue;
            }
            let key = (cand.column, cand.side);
            match self.entries.get_mut(&key) {
                None => {
                    self.entries.insert(key, cand);
                    updated = updated.saturating_add(1);
                }
                Some(existing) => {
                    let is_tighter = match cand.side {
                        domain::Side::Lower => cand.value > existing.value,
                        domain::Side::Upper => cand.value < existing.value,
                    };
                    if is_tighter {
                        *existing = cand;
                        updated = updated.saturating_add(1);
                    } else if cand.value == existing.value
                        && let Some(promoted) = promote_reach(existing.validity, cand.validity)
                    {
                        existing.validity = promoted;
                    }
                }
            }
        }

        updated
    }

    /// Removes level-local fixings that no longer apply once advancing to `active_level`.
    pub fn retain_for_level(&mut self, active_level: objective::LevelId) {
        self.entries
            .retain(|_, f| f.validity.reach().holds_at(active_level));
    }

    /// Returns all active fixings valid at `(active_level, lineage)` in canonical column order.
    #[must_use]
    pub fn active_slice(
        &self,
        active_level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
    ) -> Vec<GlobalFixing> {
        let _ = lineage;
        self.entries
            .values()
            .filter(|f| {
                f.validity.region() == validity::Region::Global
                    && f.validity.reach().holds_at(active_level)
            })
            .copied()
            .collect()
    }

    /// Number of stored global fixings.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Reduced-cost domain tightening engine computing conservative integer fixings from
/// optimal relaxation lower bounds, incumbent cutoffs, and column reduced costs.
pub struct ReducedCostFixer;

impl ReducedCostFixer {
    /// Extracts reduced-cost bound tightenings from an optimal relaxation iterate.
    ///
    /// Returns [`GlobalFixing`] candidates valid in `scope_validity` (`Global` at root depth 0
    /// when `has_exact_bound` is `true`, otherwise node-scoped), charging work onto `clock`.
    #[must_use]
    pub fn deduce_fixings(
        prob: &problem::Problem,
        trail: &trail::BranchTrail,
        reduced_costs: &[f64],
        lp_lower_bound: &number::Rational,
        incumbent_cutoff: &number::Rational,
        scope_validity: validity::Validity,
        clock: &mut clock::DetClock,
    ) -> Vec<GlobalFixing> {
        let gap_rat = incumbent_cutoff.clone() - lp_lower_bound.clone();
        let gap_f64 = gap_rat.to_f64_lossy();
        if !gap_f64.is_finite() || gap_f64 < 0.0 {
            return Vec::new();
        }
        let safe_gap = gap_f64 * GAP_SAFETY_FRACTION;
        let strict_ties_empty = prob.tie().entries().is_empty();
        let num_cols = prob.columns().len();
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(num_cols.max(1)).unwrap_or(u64::MAX),
        );

        let mut out = Vec::new();
        for (col_id, col_def) in prob.columns().iter() {
            if col_def.integrality() != column::Integrality::Integer {
                continue;
            }
            let Some(&rc) = reduced_costs.get(col_id.slot()) else {
                continue;
            };
            if !rc.is_finite() || rc.abs() <= REDUCED_COST_ZERO_TOL {
                continue;
            }
            let Some(cbox) = trail.box_of(col_id) else {
                continue;
            };
            let (Some(lo), Some(hi)) = (cbox.lower.finite(), cbox.upper.finite()) else {
                continue;
            };
            if lo >= hi {
                continue;
            }
            if rc > 0.0 {
                // Moving up from lower bound costs rc per unit: max increment = safe_gap / rc.
                let delta = compute_safe_integer_delta(safe_gap, rc, strict_ties_empty);
                if let Some(new_hi) = lo.checked_add(delta)
                    && new_hi < hi
                    && new_hi >= lo
                {
                    out.push(GlobalFixing::new(
                        col_id,
                        domain::Side::Upper,
                        new_hi,
                        scope_validity,
                    ));
                }
            } else {
                // Moving down from upper bound costs |rc| per unit: min decrement = safe_gap / |rc|.
                let delta = compute_safe_integer_delta(safe_gap, -rc, strict_ties_empty);
                if let Some(new_lo) = hi.checked_sub(delta)
                    && new_lo > lo
                    && new_lo <= hi
                {
                    out.push(GlobalFixing::new(
                        col_id,
                        domain::Side::Lower,
                        new_lo,
                        scope_validity,
                    ));
                }
            }
        }

        out
    }
}

fn compute_safe_integer_delta(gap: f64, magnitude_rc: f64, strict_ties_empty: bool) -> i64 {
    if !gap.is_finite() || !magnitude_rc.is_finite() || magnitude_rc <= REDUCED_COST_ZERO_TOL {
        return i64::MAX / 2;
    }
    let ratio = gap / magnitude_rc;
    if !ratio.is_finite() || ratio >= 1e15 {
        return i64::MAX / 2;
    }
    // Keep strictly below equality unless we want >= inc cutoff when no tie coordinates exist.
    let adjusted = if strict_ties_empty {
        (ratio - INTEGER_SAFETY_MARGIN).floor()
    } else {
        (ratio + INTEGER_SAFETY_MARGIN).floor()
    };
    let clamped = adjusted.max(0.0);

    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped >= 0.0 and ratio < 1e15 fits well inside signed i64"
    )]
    {
        clamped as i64
    }
}

fn promote_reach(
    left: validity::Validity,
    right: validity::Validity,
) -> Option<validity::Validity> {
    if left.region() != validity::Region::Global || right.region() != validity::Region::Global {
        return None;
    }
    match (left.reach(), right.reach()) {
        (validity::Reach::AllLevels, _) | (_, validity::Reach::AllLevels) => {
            Some(structure::global_validity())
        }
        (validity::Reach::After(a), validity::Reach::After(b)) => {
            let earlier = a.min(b);
            Some(objective::View::new(earlier, objective::Position::Earlier).after())
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::{builder, objective};
    use milp_exact::number;

    use crate::branch::{reduced_costs, trail};
    use crate::kernel::structure;

    #[test]
    fn reduced_cost_fixer_deduces_and_merges_valid_global_bounds() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_integer(0, 5).unwrap();
        let _ = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(x0, 10), (x1, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = mb.build().unwrap();

        let tr = trail::BranchTrail::from_problem(&prob).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let lb = number::Rational::from(10_i128);
        let inc = number::Rational::from(12_i128);
        // x0 has rc=5.0 -> delta <= floor(2/5) = 0 -> x0 <= 0!
        // x1 has rc=1.5 -> delta <= floor(2/1.5) = 1 -> x1 <= 1!
        let fixings = reduced_costs::ReducedCostFixer::deduce_fixings(
            &prob,
            &tr,
            &[5.0, 1.5],
            &lb,
            &inc,
            structure::global_validity(),
            &mut clk,
        );
        assert_eq!(fixings.len(), 2);
        assert_eq!(fixings.first().unwrap().column, x0);
        assert_eq!(fixings.first().unwrap().side, domain::Side::Upper);
        assert_eq!(fixings.first().unwrap().value, 0);
        assert_eq!(fixings.get(1).unwrap().column, x1);
        assert_eq!(fixings.get(1).unwrap().value, 1);

        let mut table = reduced_costs::GlobalFixingTable::new();
        assert_eq!(table.merge_fixings(&fixings), 2);
        assert_eq!(table.len(), 2);
    }
}
