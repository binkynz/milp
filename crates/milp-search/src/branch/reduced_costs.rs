//! Reduced-cost bound tightening from verified LP dual gaps paired with deterministic
//! global fixing synchronization across worker epochs.

use num_traits::Zero as _;

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{self, column, objective};
use milp_core::space::{node as space_node, validity};
use milp_core::util;
use milp_exact::number;
use milp_model::kernel::structure;
use milp_model::lp_bridge::verify;

use crate::branch::trail;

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

const fn side_slot(side: domain::Side) -> usize {
    match side {
        domain::Side::Lower => 0,
        domain::Side::Upper => 1,
    }
}

/// Synchronized table of global and subtree fixings deduplicated by tighter bound per `(column, side)`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GlobalFixingTable {
    entries: Vec<[Option<GlobalFixing>; 2]>,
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
            let idx = cand.column.slot();
            if idx >= self.entries.len() {
                let Some(new_len) = idx.checked_add(1) else {
                    continue;
                };
                self.entries.resize(new_len, [None, None]);
            }
            let Some(pair) = self.entries.get_mut(idx) else {
                continue;
            };
            let Some(slot) = pair.get_mut(side_slot(cand.side)) else {
                continue;
            };
            match slot {
                None => {
                    *slot = Some(cand);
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
                        && promoted != existing.validity
                    {
                        existing.validity = promoted;
                        updated = updated.saturating_add(1);
                    }
                }
            }
        }

        updated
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
            .iter()
            .flatten()
            .flatten()
            .filter(|f| {
                f.validity.region() == validity::Region::Global
                    && f.validity.reach().holds_at(active_level)
            })
            .copied()
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SafeReducedCostEntry {
    column: column::Id,
    anchor_side: domain::Side,
    anchor_value: i64,
    opposite_bound: Option<i64>,
    is_integer: bool,
    abs_rc: verify::ReducedCostMagnitude,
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
    /// The box behind the bound may exclude points that tie the incumbent.
    improving_only: bool,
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

        let zero_rc = num_rational::BigRational::zero();
        let mut entries = Vec::with_capacity(raw.entries.len());
        for src in &raw.entries {
            if src.abs_rc.approximate() <= 0.0 && src.abs_rc.to_big_rational() <= zero_rc {
                continue;
            }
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
            improving_only: ties_may_be_cut(active_level, prob, existing_fixings),
        })
    }

    /// Validity scope of this reduced-cost table.
    #[must_use]
    pub const fn validity(&self) -> validity::Validity {
        self.validity
    }

    /// Whether the LP bound alone rules out every point whose level objective is `<= cutoff`.
    #[must_use]
    pub(crate) fn bound_exceeds(&self, cutoff: &number::Rational) -> bool {
        self.raw_lp_lb > *cutoff
    }

    /// Extracts exact `(column, side, value)` domain fixings proven across every point whose
    /// level objective is `<= incumbent`, ties included.
    ///
    /// Empty when the bound was proven in a box that may exclude those ties.
    #[must_use]
    pub fn exact_optimal_face_fixings(
        &self,
        incumbent: &number::Rational,
    ) -> Vec<(column::Id, domain::Side, i64)> {
        if self.improving_only {
            return Vec::new();
        }

        self.cutoff_fixings(incumbent)
    }

    /// Extracts exact `(column, side, value)` domain fixings proven across every point of the
    /// bound's box whose level objective is `<= cutoff`.
    ///
    /// `cutoff` comes from [`super::state::ObjectiveState::strict_rc_cutoff`] at the current
    /// incumbent, which is never above the cutoff that shaped the box.
    #[must_use]
    pub(crate) fn cutoff_fixings(
        &self,
        cutoff: &number::Rational,
    ) -> Vec<(column::Id, domain::Side, i64)> {
        let gap = cutoff.to_big_rational() - self.raw_lp_lb.to_big_rational();
        let gap_f64 = (cutoff - &self.raw_lp_lb).to_f64_lossy();
        let zero = num_rational::BigRational::zero();
        #[expect(
            clippy::cast_precision_loss,
            reason = "BOUND_LIMIT = 2^53 is represented exactly in IEEE 754 f64"
        )]
        let max_free_span_f64 = 2.0 * (domain::BOUND_LIMIT as f64);
        let mut out = Vec::new();

        for entry in &self.entries {
            if gap <= zero {
                if entry.abs_rc.approximate() <= 0.0 && entry.abs_rc.to_big_rational() <= zero {
                    continue;
                }
                out.push((entry.column, entry.anchor_side.other(), entry.anchor_value));
                continue;
            }
            if !entry.is_integer {
                continue;
            }
            let rc_f64 = entry.abs_rc.approximate();
            if rc_f64.is_finite() && rc_f64 >= 1e-200 && gap_f64.is_finite() && gap_f64 >= 1e-200 {
                if let Some(opp) = entry.opposite_bound {
                    let span_u64 = opp.abs_diff(entry.anchor_value);
                    if span_u64 > 0 && span_u64 <= (1_u64 << 50) {
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "span_u64 <= 2^50 is represented exactly in IEEE 754 f64"
                        )]
                        let span_f64 = span_u64 as f64;
                        if (rc_f64 * span_f64) * 1.001 < gap_f64 {
                            continue;
                        }
                    }
                } else {
                    let free_bound_prod = max_free_span_f64 * rc_f64 * 1.001;
                    if free_bound_prod.is_finite() && gap_f64 > free_bound_prod {
                        continue;
                    }
                }
            }
            let rc_br = entry.abs_rc.to_big_rational();
            if rc_br <= zero {
                continue;
            }
            let k_max = (gap.clone() / rc_br).floor().to_integer();
            match entry.anchor_side {
                domain::Side::Lower => {
                    let target = num_bigint::BigInt::from(entry.anchor_value) + k_max;
                    if let Some(hi) = representable_bound(&target)
                        && entry.opposite_bound.is_none_or(|opp| hi < opp)
                    {
                        out.push((entry.column, domain::Side::Upper, hi));
                    }
                }
                domain::Side::Upper => {
                    let target = num_bigint::BigInt::from(entry.anchor_value) - k_max;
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

/// Whether `fixings` may hold a strict-cutoff fixing, which drops points tying the incumbent.
///
/// Only the last level without tie-breaking coordinates cuts strictly, and every fixing that
/// depends on a cutoff reaches that level alone.
fn ties_may_be_cut(
    active_level: objective::LevelId,
    prob: &problem::Problem,
    fixings: &[GlobalFixing],
) -> bool {
    prob.tie().entries().is_empty()
        && prob
            .objectives()
            .level(active_level)
            .is_none_or(|level| level.position() == objective::Position::Last)
        && fixings
            .iter()
            .any(|fx| fx.validity.reach() == validity::Reach::Level(active_level))
}

/// Reduced-cost domain tightening engine computing conservative integer fixings from
/// optimal relaxation lower bounds, incumbent cutoffs, and column reduced costs.
pub struct ReducedCostFixer;

impl ReducedCostFixer {
    /// Extracts conservative integer bound tightenings from a verified [`verify::RawReducedCostBundle`],
    /// reusing caller-owned `out` buffer.
    #[expect(
        clippy::too_many_arguments,
        reason = "reusable output buffer mirrors the reduced-cost fixing inputs"
    )]
    pub(crate) fn deduce_fixings_from_raw_into(
        prob: &problem::Problem,
        trail: &trail::BranchTrail,
        raw_rc: &verify::RawReducedCostBundle,
        lp_lower_bound: &number::Rational,
        incumbent_cutoff: &number::Rational,
        scope_validity: validity::Validity,
        clock: &mut clock::DetClock,
        out: &mut Vec<GlobalFixing>,
    ) {
        out.clear();
        let Some(safe_gap) = verify::compute_safe_gap_f64(lp_lower_bound, incumbent_cutoff) else {
            return;
        };
        clock.record(
            clock::CounterFamily::Propagation,
            util::sat_u64(raw_rc.entries.len().max(1)),
        );

        for entry in &raw_rc.entries {
            if let Some(fixing) = try_rc_bound_fixing(
                entry.column,
                prob,
                trail,
                entry.anchor_side,
                safe_gap,
                entry.abs_rc.approximate(),
                scope_validity,
            ) {
                out.push(fixing);
            }
        }
    }
}

/// A free side's far endpoint is unrepresentable past `BOUND_LIMIT`; dropping it is a valid
/// relaxation, while keeping it would break the finite-endpoint invariant.
fn representable_bound(target: &num_bigint::BigInt) -> Option<i64> {
    i64::try_from(target)
        .ok()
        .filter(|&value| domain::Bounds::admits(i128::from(value)))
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
    if !mag_rc.is_finite() || mag_rc <= verify::REDUCED_COST_ZERO_TOL {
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
    let delta = verify::compute_safe_integer_delta(safe_gap, mag_rc);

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
    use milp_core::problem::{self, builder, column, objective};
    use milp_core::space::validity;
    use milp_core::util;
    use milp_exact::{number, value};
    use milp_model::kernel::structure;
    use milp_model::lp_bridge::verify;

    use crate::branch::{reduced_costs, test_helpers, trail};

    fn deduce_fixings(
        prob: &problem::Problem,
        trail: &trail::BranchTrail,
        reduced_costs_slice: &[f64],
        lp_lower_bound: &number::Rational,
        incumbent_cutoff: &number::Rational,
        scope_validity: validity::Validity,
        clock: &mut clock::DetClock,
    ) -> Vec<reduced_costs::GlobalFixing> {
        let Some(safe_gap) = verify::compute_safe_gap_f64(lp_lower_bound, incumbent_cutoff) else {
            return Vec::new();
        };
        let num_cols = prob.columns().len();
        clock.record(
            clock::CounterFamily::Propagation,
            util::sat_u64(num_cols.max(1)),
        );

        let mut out = Vec::new();
        for (col_id, _) in prob.columns().iter() {
            let Some(&rc) = reduced_costs_slice.get(col_id.slot()) else {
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
            if let Some(fixing) = super::try_rc_bound_fixing(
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

    #[test]
    fn merge_fixings_skips_spurious_updates_for_identical_or_weaker_reach() {
        let x0 = column::Id::new(0);
        let all_levels = structure::global_validity();
        let after_0 =
            objective::View::new(objective::LevelId::new(0), objective::Position::Earlier).after();
        let after_1 =
            objective::View::new(objective::LevelId::new(1), objective::Position::Earlier).after();

        let mut table = reduced_costs::GlobalFixingTable::new();
        assert_eq!(
            table.merge_fixings(&[reduced_costs::GlobalFixing::new(
                x0,
                domain::Side::Upper,
                0,
                after_1,
            )]),
            1
        );
        // Identical reach must not report an update.
        assert_eq!(
            table.merge_fixings(&[reduced_costs::GlobalFixing::new(
                x0,
                domain::Side::Upper,
                0,
                after_1,
            )]),
            0
        );
        // Strictly earlier reach promotes and reports 1 update.
        assert_eq!(
            table.merge_fixings(&[reduced_costs::GlobalFixing::new(
                x0,
                domain::Side::Upper,
                0,
                after_0,
            )]),
            1
        );
        // Weaker reach must not report an update or downgrade reach.
        assert_eq!(
            table.merge_fixings(&[reduced_costs::GlobalFixing::new(
                x0,
                domain::Side::Upper,
                0,
                after_1,
            )]),
            0
        );
        assert!(
            table
                .active_slice(objective::LevelId::new(1), None)
                .iter()
                .any(|f| f.validity == after_0)
        );
        // Promoting to AllLevels reports 1 update, then repeating AllLevels reports 0.
        assert_eq!(
            table.merge_fixings(&[reduced_costs::GlobalFixing::new(
                x0,
                domain::Side::Upper,
                0,
                all_levels,
            )]),
            1
        );
        assert_eq!(
            table.merge_fixings(&[reduced_costs::GlobalFixing::new(
                x0,
                domain::Side::Upper,
                0,
                all_levels,
            )]),
            0
        );
    }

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

        let tr = test_helpers::trail_from_problem(&prob).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let lb = number::Rational::from(10_i128);
        let inc = number::Rational::from(12_i128);
        // x0 has rc=5.0 -> delta <= floor(2/5) = 0 -> x0 <= 0!
        // x1 has rc=1.5 -> delta <= floor(2/1.5) = 1 -> x1 <= 1!
        let fixings = deduce_fixings(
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
        assert_eq!(
            table.active_slice(objective::LevelId::new(0), None).len(),
            2
        );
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
            abs_rc: verify::ReducedCostMagnitude::from_rational(number::Rational::from(1_i64)),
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

        let tr = test_helpers::trail_from_problem(&prob).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let lb = number::Rational::from(10_i128);
        // Gap = 2.000001:
        // - x0 (rc=1.0): x0 = 2 has obj = 12.0 < 12.000001, so delta MUST be >= 2 (never 1!).
        // - x1 (rc=2.0): x1 = 1 has obj = 12.0 < 12.000001, so delta >= 1.
        // - x2 (rc=1e-7): simplex dual noise below REDUCED_COST_ZERO_TOL must NOT fix anything.
        let inc = number::Rational::new(2_000_001, 1_000_000).unwrap() + lb.clone();
        let fixings = deduce_fixings(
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
            deduce_fixings(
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

    #[test]
    fn exact_optimal_face_fixings_matches_exact_bigrational_reference_across_ladder() {
        use num_traits::Zero as _;

        use milp_exact::wide;

        type RefSpec = (
            column::Id,
            domain::Side,
            i64,
            Option<i64>,
            bool,
            number::Rational,
        );

        fn naive_reference(
            raw_lp_lb: &number::Rational,
            incumbent: &number::Rational,
            specs: &[RefSpec],
        ) -> Vec<(column::Id, domain::Side, i64)> {
            let gap = incumbent.to_big_rational() - raw_lp_lb.to_big_rational();
            let zero = num_rational::BigRational::zero();
            let mut out = Vec::new();
            for &(col, side, anchor, opp, is_int, ref rc) in specs {
                if gap <= zero {
                    out.push((col, side.other(), anchor));
                    continue;
                }
                if !is_int {
                    continue;
                }
                let rc_br = rc.to_big_rational();
                if rc_br <= zero {
                    continue;
                }
                let k_max = (gap.clone() / rc_br).floor().to_integer();
                match side {
                    domain::Side::Lower => {
                        let target = num_bigint::BigInt::from(anchor) + k_max;
                        if let Some(hi) = i64::try_from(&target)
                            .ok()
                            .filter(|&v| domain::Bounds::admits(i128::from(v)))
                            && opp.is_none_or(|o| hi < o)
                        {
                            out.push((col, domain::Side::Upper, hi));
                        }
                    }
                    domain::Side::Upper => {
                        let target = num_bigint::BigInt::from(anchor) - k_max;
                        if let Some(lo) = i64::try_from(&target)
                            .ok()
                            .filter(|&v| domain::Bounds::admits(i128::from(v)))
                            && opp.is_none_or(|o| lo > o)
                        {
                            out.push((col, domain::Side::Lower, lo));
                        }
                    }
                }
            }
            out
        }

        let exponents = [0_u16, 64, 140, 220];
        for n in [4_usize, 64, 512] {
            let mut mb = builder::Builder::new();
            let mut cols = Vec::with_capacity(n);
            let mut obj_terms = Vec::with_capacity(n);
            for i in 0..n {
                let c = match i % 4 {
                    0 => mb.add_binary().unwrap(),
                    1 => mb.add_integer(-5, 25).unwrap(),
                    2 => {
                        if i % 3 == 1 {
                            mb.sided(
                                column::Column::sided(
                                    column::Side::Free,
                                    column::Side::Finite(0),
                                    column::Integrality::Integer,
                                )
                                .unwrap(),
                            )
                            .unwrap()
                        } else {
                            mb.sided(
                                column::Column::sided(
                                    column::Side::Finite(0),
                                    column::Side::Free,
                                    column::Integrality::Integer,
                                )
                                .unwrap(),
                            )
                            .unwrap()
                        }
                    }
                    _ => mb.add_continuous(0, 100).unwrap(),
                };
                cols.push(c);
                obj_terms.push((c, 1_i64));
            }
            let _ = mb
                .add_level(
                    objective::Sense::Minimize,
                    obj_terms,
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .unwrap();
            let prob = mb.build().unwrap();
            let (level, _) = prob.objectives().levels().next().unwrap();

            let mut entries = Vec::with_capacity(n);
            let mut ref_specs = Vec::with_capacity(n);
            for (i, &col) in cols.iter().enumerate() {
                let exp = exponents.get(i % exponents.len()).copied().unwrap_or(0);
                let mant = i128::try_from((i % 19) + 1).unwrap() << (exp % 32);
                let signed_val = if i % 3 == 1 {
                    value::Value::new(wide::Wide::from_i128(-mant), exp)
                } else {
                    value::Value::new(wide::Wide::from_i128(mant), exp)
                };
                let (side, abs_mag) = if signed_val.sign().is_lt() {
                    (
                        domain::Side::Upper,
                        verify::ReducedCostMagnitude::from_negative_value(signed_val),
                    )
                } else {
                    (
                        domain::Side::Lower,
                        verify::ReducedCostMagnitude::from_positive_value(signed_val),
                    )
                };
                let (s_lo, s_hi, opp, is_int) = match i % 4 {
                    0 => (
                        0,
                        1,
                        Some(if side == domain::Side::Lower { 1 } else { 0 }),
                        true,
                    ),
                    1 => (
                        -5,
                        25,
                        Some(if side == domain::Side::Lower { 25 } else { -5 }),
                        true,
                    ),
                    2 => {
                        if side == domain::Side::Upper {
                            (-domain::BOUND_LIMIT, 0, None, true)
                        } else {
                            (0, domain::BOUND_LIMIT, None, true)
                        }
                    }
                    _ => (
                        0,
                        100,
                        Some(if side == domain::Side::Lower { 100 } else { 0 }),
                        false,
                    ),
                };
                let anchor = if side == domain::Side::Lower {
                    s_lo
                } else {
                    s_hi
                };
                ref_specs.push((col, side, anchor, opp, is_int, abs_mag.to_rational()));
                entries.push(verify::RawReducedCost {
                    column: col,
                    anchor_side: side,
                    session_lower: s_lo,
                    session_upper: s_hi,
                    abs_rc: abs_mag,
                });
            }

            let lp_lb_val = value::Value::from_i128(10);
            let raw = verify::RawReducedCostBundle {
                lp_bound: lp_lb_val,
                entries,
            };
            let table = reduced_costs::SafeReducedCostTable::from_root_outcome(
                level,
                prob.validity(),
                0,
                &prob,
                &raw,
                &[],
            )
            .unwrap();
            let raw_lb = number::Rational::from_value(lp_lb_val);

            let eps = number::Rational::new(1, 1_000_000_000_000).unwrap();
            let test_gaps = [
                number::Rational::from(-1_i64),
                number::Rational::from(0_i64),
                eps.clone(),
                number::Rational::from(1_i64) - eps.clone(),
                number::Rational::from(1_i64),
                number::Rational::from(1_i64) + eps.clone(),
                number::Rational::from(30_i64),
                number::Rational::from(1_000_000_000_000_i64),
            ];
            for g in test_gaps {
                let inc = raw_lb.clone() + g;
                let got = table.exact_optimal_face_fixings(&inc);
                let expected = naive_reference(&raw_lb, &inc, &ref_specs);
                assert_eq!(got, expected, "mismatch at n={n} inc={inc}");
            }
        }
    }

    #[test]
    fn filtered_reduced_cost_extraction_preserves_fixings_and_prunes_dominated() {
        use std::sync::Arc;

        use milp_core::problem::constraint;
        use milp_model::policy;
        use milp_simplex::{model as simplex_model, policy as simplex_policy, session, solve};

        // Problem: min x0 + 10 x1 + 2 x2 + 100 x_fixed + 5 x_cont,
        // s.t. x0 >= 1, x1 >= 0, x2 >= 0, x_fixed == 1, x_cont >= 0.
        let mut mb = builder::Builder::new();
        let px0 = mb.add_integer(1, 5).unwrap();
        let px1 = mb.add_binary().unwrap();
        let px2 = mb.add_integer(0, 10).unwrap();
        let pxf = mb.add_integer(1, 1).unwrap();
        let pxc = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(px0, 1), (px1, 1), (px2, 1), (pxf, 1), (pxc, 1)],
            domain::Range::AtLeast(2),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(px0, 1), (px1, 10), (px2, 2), (pxf, 100), (pxc, 5)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let mut sb = simplex_model::builder::Builder::new();
        let x0 = sb
            .column(simplex_model::column::Bounds::new(1, 5).unwrap())
            .unwrap();
        let x1 = sb
            .column(simplex_model::column::Bounds::new(0, 1).unwrap())
            .unwrap();
        let x2 = sb
            .column(simplex_model::column::Bounds::new(0, 10).unwrap())
            .unwrap();
        let xf = sb
            .column(simplex_model::column::Bounds::new(1, 1).unwrap())
            .unwrap();
        let xc = sb
            .column(simplex_model::column::Bounds::new(0, 10).unwrap())
            .unwrap();
        sb.row(
            simplex_model::term::Terms::from_values([(x0, 1), (x1, 1), (x2, 1), (xf, 1), (xc, 1)])
                .unwrap(),
            domain::Range::AtLeast(2),
        )
        .unwrap();
        let (sb, _) = sb
            .objective(
                simplex_model::term::Terms::from_values([
                    (x0, 1),
                    (x1, 10),
                    (x2, 2),
                    (xf, 100),
                    (xc, 5),
                ])
                .unwrap(),
            )
            .unwrap();
        let sm = Arc::new(sb.build());
        let mut sess = session::Session::new(
            sm,
            simplex_policy::SimplexPolicy {
                bound: simplex_policy::BoundEvaluationPolicy::Direct,
                ..Default::default()
            },
        );
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(200)))
            .with_bound(simplex_policy::BoundEvaluationPolicy::Direct);
        let view = match sess.solve_with_clock(req, None, &mut clk).unwrap() {
            solve::Outcome::Optimal(view) => view,
            other => panic!("expected optimal LP, got {other:?}"),
        };
        let col_map = [x0, x1, x2, xf, xc];
        let col_int = [
            column::Integrality::Integer,
            column::Integrality::Integer,
            column::Integrality::Integer,
            column::Integrality::Integer,
            column::Integrality::Continuous,
        ];
        let tr = test_helpers::trail_from_problem(&prob).unwrap();

        // LP optimal objective = 1 + 100 = 101; nonbasic rc: x1=10, x2=2, xc=5.
        // Cutoff = 105 -> gap = 4: x1 (rc=10, delta=0 < 1) fixes x1<=0; x2 (rc=2, delta=2 < 10) fixes x2<=2.
        let cutoff = number::Rational::from(105_i64);
        let mut clk_all =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let bundle_all = verify::extract_safe_reduced_costs_filtered(
            &view,
            &col_map,
            &col_int,
            policy::BoundEvalMode::Direct,
            None,
            &mut clk_all,
        )
        .unwrap()
        .unwrap();
        let mut clk_filt =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let bundle_filt = verify::extract_safe_reduced_costs_filtered(
            &view,
            &col_map,
            &col_int,
            policy::BoundEvalMode::Direct,
            Some(&cutoff),
            &mut clk_filt,
        )
        .unwrap()
        .unwrap();

        assert!(
            bundle_filt.entries.len() <= bundle_all.entries.len(),
            "filtered entries should exclude fixed/non-tightening columns"
        );
        // Fixed column `xf` must not survive filtered extraction.
        assert!(!bundle_filt.entries.iter().any(|e| e.column == pxf));

        let lp_lb = number::Rational::from_value(bundle_all.lp_bound);
        let mut clk_prop_all =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut fix_all = Vec::new();
        reduced_costs::ReducedCostFixer::deduce_fixings_from_raw_into(
            &prob,
            &tr,
            &bundle_all,
            &lp_lb,
            &cutoff,
            structure::global_validity(),
            &mut clk_prop_all,
            &mut fix_all,
        );
        let mut clk_prop_filt =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut fix_filt = Vec::new();
        reduced_costs::ReducedCostFixer::deduce_fixings_from_raw_into(
            &prob,
            &tr,
            &bundle_filt,
            &lp_lb,
            &cutoff,
            structure::global_validity(),
            &mut clk_prop_filt,
            &mut fix_filt,
        );
        assert_eq!(fix_filt, fix_all);
        assert!(
            clk_prop_filt.family_count(clock::CounterFamily::Propagation)
                <= clk_prop_all.family_count(clock::CounterFamily::Propagation)
        );

        // Looser cutoff where gap = 250 prevents both x1 (delta=25 >= 1) and x2 (delta=125 >= 10).
        let loose_cutoff = number::Rational::from(351_i64);
        let bundle_none = verify::extract_safe_reduced_costs_filtered(
            &view,
            &col_map,
            &col_int,
            policy::BoundEvalMode::Direct,
            Some(&loose_cutoff),
            &mut clk_filt,
        )
        .unwrap();
        assert!(bundle_none.is_none());

        // Dominated cutoff (< lp_bound = 101) returns None with zero Scan ops charged.
        let mut clk_dom =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let dom_cutoff = number::Rational::from(100_i64);
        let bundle_dom = verify::extract_safe_reduced_costs_filtered(
            &view,
            &col_map,
            &col_int,
            policy::BoundEvalMode::Direct,
            Some(&dom_cutoff),
            &mut clk_dom,
        )
        .unwrap();
        assert!(bundle_dom.is_none());
        assert_eq!(clk_dom.family_count(clock::CounterFamily::Scan), 0);
        assert_eq!(
            verify::ReducedCostMagnitude::from_positive_value(value::Value::from_i128(8)),
            verify::ReducedCostMagnitude::from_rational(number::Rational::from(8_i64)),
        );
    }

    #[test]
    fn optimal_face_fixings_ignores_zero_reduced_cost_at_zero_gap() {
        let mut mb = builder::Builder::new();
        let x = mb.add_binary().unwrap();
        let _ = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(x, 0)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = mb.build().unwrap();
        let raw = verify::RawReducedCostBundle {
            lp_bound: value::Value::from_i128(0),
            entries: vec![verify::RawReducedCost {
                column: x,
                anchor_side: domain::Side::Lower,
                session_lower: 0,
                session_upper: 1,
                abs_rc: verify::ReducedCostMagnitude::from_rational(number::Rational::zero()),
            }],
        };
        let (level, _) = prob.objectives().levels().next().unwrap();
        assert!(
            reduced_costs::SafeReducedCostTable::from_root_outcome(
                level,
                prob.validity(),
                0,
                &prob,
                &raw,
                &[],
            )
            .is_none()
        );

        let direct_table = reduced_costs::SafeReducedCostTable {
            raw_lp_lb: number::Rational::zero(),
            validity: prob.validity(),
            entries: vec![super::SafeReducedCostEntry {
                column: x,
                anchor_side: domain::Side::Lower,
                anchor_value: 0,
                opposite_bound: Some(1),
                is_integer: true,
                abs_rc: verify::ReducedCostMagnitude::from_rational(number::Rational::zero()),
            }],
            improving_only: false,
        };
        assert!(
            direct_table
                .exact_optimal_face_fixings(&number::Rational::zero())
                .is_empty()
        );
    }
}
