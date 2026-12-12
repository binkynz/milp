//! Reduced-cost bound tightening from verified LP dual gaps paired with deterministic
//! global fixing synchronization across worker epochs.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_traits::Zero as _;

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{self, column, objective};
use milp_core::space::{node as space_node, validity};
use milp_exact::number;

use crate::branch::trail;
use crate::kernel::structure;
use crate::lp_bridge::verify;

const REDUCED_COST_ZERO_TOL: f64 = 1e-5;
const GAP_SAFETY_UPPER_FRACTION: f64 = 1.0 + 1e-6;
const GAP_SAFETY_ABS_EPS: f64 = 1e-9;
const RC_SAFETY_LOWER_FRACTION: f64 = 1.0 - 1e-6;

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

#[derive(Clone, Debug, PartialEq, Eq)]
struct SafeReducedCostEntry {
    column: column::Id,
    anchor_side: domain::Side,
    anchor_value: i64,
    opposite_bound: Option<i64>,
    is_integer: bool,
    abs_rc: number::Rational,
}

/// Exact root-LP reduced-cost table proving bound fixings across the optimal face once settled.
///
/// Stores nonbasic structural columns anchored at a finite non-steering bound paired with an
/// exact positive reduced-cost magnitude `|rc|` and unrounded `raw_lp_lb = lp_bound + offset`.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafeReducedCostTable {
    raw_lp_lb: number::Rational,
    validity: validity::Validity,
    entries: Vec<SafeReducedCostEntry>,
}

impl SafeReducedCostTable {
    /// Captures exact anchored reduced costs from an optimal root LP proof bundle.
    #[must_use]
    pub fn from_root_outcome(
        active_level: objective::LevelId,
        validity: validity::Validity,
        objective_offset: i128,
        prob: &problem::Problem,
        raw: &verify::RawReducedCostBundle,
        existing_fixings: &[GlobalFixing],
    ) -> Option<Self> {
        if raw.entries.is_empty() {
            return None;
        }
        let n_cols = prob.columns().len();
        let mut cur_lo: Vec<Option<i64>> = prob
            .columns()
            .iter()
            .map(|(_, c)| c.lower().finite())
            .collect();
        let mut cur_hi: Vec<Option<i64>> = prob
            .columns()
            .iter()
            .map(|(_, c)| c.upper().finite())
            .collect();
        for fx in existing_fixings {
            if !fx.validity.reach().holds_at(active_level)
                || fx.validity.region() != validity::Region::Global
            {
                continue;
            }
            let idx = fx.column.slot();
            if idx < n_cols {
                match fx.side {
                    domain::Side::Lower => {
                        if let Some(slot) = cur_lo.get_mut(idx) {
                            *slot = Some(slot.map_or(fx.value, |v| v.max(fx.value)));
                        }
                    }
                    domain::Side::Upper => {
                        if let Some(slot) = cur_hi.get_mut(idx) {
                            *slot = Some(slot.map_or(fx.value, |v| v.min(fx.value)));
                        }
                    }
                }
            }
        }

        let mut entries = Vec::with_capacity(raw.entries.len());
        for src in &raw.entries {
            let Some(col) = prob.columns().get(src.column) else {
                continue;
            };
            let idx = src.column.slot();
            let lo = cur_lo.get(idx).copied().flatten();
            let hi = cur_hi.get(idx).copied().flatten();
            let is_integer = col.integrality() == column::Integrality::Integer;
            match src.anchor_side {
                domain::Side::Lower => {
                    let Some(prob_lo) = lo else {
                        continue;
                    };
                    let anchor_val = prob_lo.max(src.session_lower);
                    if hi.is_some_and(|u| anchor_val >= u) {
                        continue;
                    }
                    entries.push(SafeReducedCostEntry {
                        column: src.column,
                        anchor_side: domain::Side::Lower,
                        anchor_value: anchor_val,
                        opposite_bound: hi,
                        is_integer,
                        abs_rc: src.abs_rc.clone(),
                    });
                }
                domain::Side::Upper => {
                    let Some(prob_hi) = hi else {
                        continue;
                    };
                    let anchor_val = prob_hi.min(src.session_upper);
                    if lo.is_some_and(|l| anchor_val <= l) {
                        continue;
                    }
                    entries.push(SafeReducedCostEntry {
                        column: src.column,
                        anchor_side: domain::Side::Upper,
                        anchor_value: anchor_val,
                        opposite_bound: lo,
                        is_integer,
                        abs_rc: src.abs_rc.clone(),
                    });
                }
            }
        }

        if entries.is_empty() {
            return None;
        }
        let raw_lp_lb =
            number::Rational::from_value(raw.lp_bound) + number::Rational::from(objective_offset);

        Some(Self {
            raw_lp_lb,
            validity,
            entries,
        })
    }

    /// Returns the unrounded exact root LP dual lower bound (including objective offset).
    #[must_use]
    pub const fn raw_lp_lb(&self) -> &number::Rational {
        &self.raw_lp_lb
    }

    /// Validity scope of this reduced-cost table.
    #[must_use]
    pub const fn validity(&self) -> validity::Validity {
        self.validity
    }

    /// Extracts exact `(column, side, value)` domain fixings proven across every point whose
    /// level objective is `<= incumbent`.
    #[must_use]
    pub fn exact_optimal_face_fixings(
        &self,
        incumbent: &number::Rational,
    ) -> Vec<(column::Id, domain::Side, i64)> {
        let gap = incumbent.to_big_rational() - self.raw_lp_lb.to_big_rational();
        let zero = num_rational::BigRational::zero();
        let mut out = Vec::new();

        for entry in &self.entries {
            if gap <= zero {
                out.push((entry.column, entry.anchor_side.other(), entry.anchor_value));
                continue;
            }
            if !entry.is_integer {
                continue;
            }
            let rc_br = entry.abs_rc.to_big_rational();
            if rc_br <= zero {
                continue;
            }
            let k_max = (gap.clone() / rc_br).floor().to_integer();
            match entry.anchor_side {
                domain::Side::Lower => {
                    let target = BigInt::from(entry.anchor_value) + k_max;
                    if let Some(hi) = representable_bound(&target)
                        && entry.opposite_bound.is_none_or(|opp| hi < opp)
                    {
                        out.push((entry.column, domain::Side::Upper, hi));
                    }
                }
                domain::Side::Upper => {
                    let target = BigInt::from(entry.anchor_value) - k_max;
                    if let Some(lo) = representable_bound(&target)
                        && entry.opposite_bound.is_none_or(|opp| lo > opp)
                    {
                        out.push((entry.column, domain::Side::Lower, lo));
                    }
                }
            }
        }

        out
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
        let Some(safe_gap) = compute_safe_gap_f64(lp_lower_bound, incumbent_cutoff) else {
            return Vec::new();
        };
        let num_cols = prob.columns().len();
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(num_cols.max(1)).unwrap_or(u64::MAX),
        );

        let mut out = Vec::new();
        for (col_id, _) in prob.columns().iter() {
            let Some(&rc) = reduced_costs.get(col_id.slot()) else {
                continue;
            };
            if !rc.is_finite() {
                continue;
            }
            let (anchor_side, mag_rc) = if rc > 0.0 {
                (domain::Side::Lower, rc)
            } else {
                (domain::Side::Upper, -rc)
            };
            if let Some(fixing) = try_rc_bound_fixing(
                col_id,
                prob,
                trail,
                anchor_side,
                safe_gap,
                mag_rc,
                scope_validity,
            ) {
                out.push(fixing);
            }
        }

        out
    }

    /// Extracts conservative integer bound tightenings from a verified [`verify::RawReducedCostBundle`].
    #[must_use]
    pub(crate) fn deduce_fixings_from_raw(
        prob: &problem::Problem,
        trail: &trail::BranchTrail,
        raw_rc: &verify::RawReducedCostBundle,
        lp_lower_bound: &number::Rational,
        incumbent_cutoff: &number::Rational,
        scope_validity: validity::Validity,
        clock: &mut clock::DetClock,
    ) -> Vec<GlobalFixing> {
        let Some(safe_gap) = compute_safe_gap_f64(lp_lower_bound, incumbent_cutoff) else {
            return Vec::new();
        };
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(raw_rc.entries.len().max(1)).unwrap_or(u64::MAX),
        );

        let mut out = Vec::new();
        for entry in &raw_rc.entries {
            if let Some(fixing) = try_rc_bound_fixing(
                entry.column,
                prob,
                trail,
                entry.anchor_side,
                safe_gap,
                entry.abs_rc.to_f64_lossy(),
                scope_validity,
            ) {
                out.push(fixing);
            }
        }

        out
    }
}

/// A free side's far endpoint is unrepresentable past `BOUND_LIMIT`; dropping it is a valid
/// relaxation, while keeping it would break the finite-endpoint invariant.
fn representable_bound(target: &BigInt) -> Option<i64> {
    i64::try_from(target)
        .ok()
        .filter(|&value| domain::Bounds::admits(i128::from(value)))
}

fn compute_safe_gap_f64(
    lp_lower_bound: &number::Rational,
    incumbent_cutoff: &number::Rational,
) -> Option<f64> {
    if incumbent_cutoff < lp_lower_bound {
        return None;
    }
    let gap_rat = incumbent_cutoff.clone() - lp_lower_bound.clone();
    let gap_f64 = gap_rat.to_f64_lossy();
    if !gap_f64.is_finite() || gap_f64 < 0.0 {
        return None;
    }
    // Widen the gap conservatively so finite `f64` rounding never under-estimates `floor(gap / |rc|)`.
    Some(gap_f64 * GAP_SAFETY_UPPER_FRACTION + GAP_SAFETY_ABS_EPS)
}

fn try_rc_bound_fixing(
    col_id: column::Id,
    prob: &problem::Problem,
    trail: &trail::BranchTrail,
    anchor_side: domain::Side,
    safe_gap: f64,
    mag_rc: f64,
    scope_validity: validity::Validity,
) -> Option<GlobalFixing> {
    let col_def = prob.columns().get(col_id)?;
    if col_def.integrality() != column::Integrality::Integer {
        return None;
    }
    if !mag_rc.is_finite() || mag_rc <= REDUCED_COST_ZERO_TOL {
        return None;
    }
    let cbox = trail.box_of(col_id)?;
    let (lo, hi) = (cbox.lower.finite()?, cbox.upper.finite()?);
    if lo >= hi {
        return None;
    }
    if trail.origin_of(col_id, anchor_side) != trail::BoxOrigin::Exact {
        return None;
    }
    let delta = compute_safe_integer_delta(safe_gap, mag_rc);

    match anchor_side {
        domain::Side::Lower => lo
            .checked_add(delta)
            .filter(|&new_hi| new_hi < hi && new_hi >= lo)
            .map(|new_hi| GlobalFixing::new(col_id, domain::Side::Upper, new_hi, scope_validity)),
        domain::Side::Upper => hi
            .checked_sub(delta)
            .filter(|&new_lo| new_lo > lo && new_lo <= hi)
            .map(|new_lo| GlobalFixing::new(col_id, domain::Side::Lower, new_lo, scope_validity)),
    }
}

fn compute_safe_integer_delta(gap: f64, magnitude_rc: f64) -> i64 {
    if !gap.is_finite() || !magnitude_rc.is_finite() || magnitude_rc <= REDUCED_COST_ZERO_TOL {
        return i64::MAX / 2;
    }
    let safe_rc = magnitude_rc * RC_SAFETY_LOWER_FRACTION;
    if !safe_rc.is_finite() || safe_rc <= 0.0 {
        return i64::MAX / 2;
    }
    let ratio = gap / safe_rc;
    if !ratio.is_finite() || ratio >= 1e15 {
        return i64::MAX / 2;
    }
    let clamped = ratio.floor().max(0.0);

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
    use milp_core::problem::{builder, column, objective};
    use milp_exact::{number, value};

    use crate::branch::{reduced_costs, trail};
    use crate::kernel::structure;
    use crate::lp_bridge::verify;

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

    #[test]
    fn optimal_face_fixings_skip_bounds_past_the_limit_on_a_free_side() {
        let mut mb = builder::Builder::new();
        let up = mb
            .sided(
                column::Column::sided(
                    column::Side::Finite(0),
                    column::Side::Free,
                    column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        let down = mb
            .sided(
                column::Column::sided(
                    column::Side::Free,
                    column::Side::Finite(0),
                    column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        let _ = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(up, 1), (down, -1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = mb.build().unwrap();
        let entry = |col, anchor_side| verify::RawReducedCost {
            column: col,
            anchor_side,
            session_lower: -domain::BOUND_LIMIT,
            session_upper: domain::BOUND_LIMIT,
            abs_rc: number::Rational::from(1_i64),
        };
        let raw = verify::RawReducedCostBundle {
            lp_bound: value::Value::from_i128(0),
            entries: vec![
                entry(up, domain::Side::Lower),
                entry(down, domain::Side::Upper),
            ],
        };
        let (level, _) = prob.objectives().levels().next().unwrap();
        let table = reduced_costs::SafeReducedCostTable::from_root_outcome(
            level,
            prob.validity(),
            0,
            &prob,
            &raw,
            &[],
        )
        .unwrap();

        // With `|rc| = 1` the gap is the implied distance from the anchor.
        let limit = i128::from(domain::BOUND_LIMIT);
        for gap in [limit - 1, limit, limit + 1, limit * 4] {
            let fixings = table.exact_optimal_face_fixings(&number::Rational::from(gap));
            if gap <= limit {
                let bound = i64::try_from(gap).unwrap();
                assert_eq!(
                    fixings,
                    vec![
                        (up, domain::Side::Upper, bound),
                        (down, domain::Side::Lower, -bound)
                    ]
                );
            } else {
                assert!(fixings.is_empty(), "gap {gap} emitted {fixings:?}");
            }
        }
    }

    #[test]
    fn deduce_fixings_avoids_over_fixing_near_integer_boundaries_and_noise() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 10).unwrap();
        let x1 = mb.add_integer(0, 10).unwrap();
        let x2 = mb.add_integer(0, 10).unwrap();
        let _ = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(x0, 1), (x1, 2), (x2, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = mb.build().unwrap();

        let tr = trail::BranchTrail::from_problem(&prob).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let lb = number::Rational::from(10_i128);
        // Gap = 2.000001:
        // - x0 (rc=1.0): x0 = 2 has obj = 12.0 < 12.000001, so delta MUST be >= 2 (never 1!).
        // - x1 (rc=2.0): x1 = 1 has obj = 12.0 < 12.000001, so delta >= 1.
        // - x2 (rc=1e-7): simplex dual noise below REDUCED_COST_ZERO_TOL must NOT fix anything.
        let inc = number::Rational::new(2_000_001, 1_000_000).unwrap() + lb.clone();
        let fixings = reduced_costs::ReducedCostFixer::deduce_fixings(
            &prob,
            &tr,
            &[1.0, 2.0, 1e-7],
            &lb,
            &inc,
            structure::global_validity(),
            &mut clk,
        );
        let fx_x0 = fixings.iter().find(|f| f.column == x0).expect("x0 fixing");
        assert!(fx_x0.value >= 2, "must not over-fix x0 to {}", fx_x0.value);
        let fx_x1 = fixings.iter().find(|f| f.column == x1).expect("x1 fixing");
        assert!(fx_x1.value >= 1, "must not over-fix x1 to {}", fx_x1.value);
        assert!(
            !fixings.iter().any(|f| f.column == x2),
            "dual-noise reduced cost must not emit fixing"
        );

        // Negative rational gap must return empty immediately.
        let lower_inc = number::Rational::from(9_i128);
        assert!(
            reduced_costs::ReducedCostFixer::deduce_fixings(
                &prob,
                &tr,
                &[5.0, 5.0, 5.0],
                &lb,
                &lower_inc,
                structure::global_validity(),
                &mut clk,
            )
            .is_empty()
        );
    }
}
