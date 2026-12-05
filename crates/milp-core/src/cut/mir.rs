//! Complemented mixed-integer rounding.
//!
//! # References
//!
//! - Hugues Marchand, Laurence A. Wolsey (2001). Aggregation and mixed integer rounding to solve MIPs. Operations Research 49(3):363-371.
//! - George L. Nemhauser, Laurence A. Wolsey (1988). Integer and Combinatorial Optimization. Wiley, New York.
//! - Kati Wolter (2006). Implementation of Cutting Plane Separators for Mixed Integer Programs. Diplomarbeit, Technische Universität Berlin.

pub(crate) mod gmi {
    //! Gomory mixed-integer cut as MIR on a tableau row.
    //!
    //! # References
    //!
    //! - Ralph E. Gomory (1960). An algorithm for the mixed integer problem. Research Memorandum RM-2597, The RAND Corporation, Santa Monica.
    //! - Gérard Cornuéjols (2008). Valid inequalities for mixed integer linear programs. Mathematical Programming Ser. B 112(1):3-44.

    use std::collections::BTreeMap;

    use crate::cut::exact;
    use crate::cut::gomory::{self, base};
    use crate::cut::mir;
    use crate::lp::{column, map};
    use crate::model::column as core_column;

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Gmi {
        terms: Vec<(gomory::Var, i128, mir::Shift, core_column::Integrality)>,
        upper: i128,
        divisor: i128,
    }

    impl Gmi {
        pub(crate) fn new(
            base: &base::ActivityBase,
            complements: &BTreeMap<gomory::Var, mir::Shift>,
            candidate: gomory::Var,
            map: &map::Map,
        ) -> Result<Gmi, gomory::Skip> {
            let overflow = || gomory::Skip::OverflowRound;
            let shifted = base
                .terms()
                .map(|(var, coefficient)| {
                    let shift = *complements.get(&var).ok_or(gomory::Skip::Unbounded)?;
                    let integrality = base.integrality(var, map).ok_or(gomory::Skip::Unbounded)?;
                    let (value, constant) = shift.apply(coefficient).ok_or_else(overflow)?;
                    Ok((var, value, shift, integrality, constant))
                })
                .collect::<Result<Vec<_>, gomory::Skip>>()?;
            let upper = shifted
                .iter()
                .try_fold(0_i128, |upper, (_, _, _, _, constant)| {
                    upper.checked_sub(*constant)
                })
                .ok_or_else(overflow)?;
            let own = shifted
                .iter()
                .find(|(var, ..)| *var == candidate)
                .map_or(0, |(_, value, ..)| *value);
            if own == 0 {
                return Err(gomory::Skip::DivisorZero);
            }
            let sign: i128 = own.signum();

            Ok(Gmi {
                terms: shifted
                    .into_iter()
                    .map(|(var, value, shift, integrality, _)| {
                        Some((var, value.checked_mul(sign)?, shift, integrality))
                    })
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(overflow)?,
                upper: upper.checked_mul(sign).ok_or_else(overflow)?,
                divisor: own.checked_abs().ok_or_else(overflow)?,
            })
        }

        pub(crate) fn divisor(&self) -> i128 {
            self.divisor
        }

        pub(crate) fn upper(&self) -> i128 {
            self.upper
        }

        pub(crate) fn terms(&self) -> &[(gomory::Var, i128, mir::Shift, core_column::Integrality)] {
            &self.terms
        }

        pub(crate) fn fraction(&self, k: i128) -> Option<f64> {
            let upper = self.upper.checked_mul(k)?;

            Some(upper.rem_euclid(self.divisor) as f64 / self.divisor as f64)
        }

        pub(crate) fn round(
            &self,
            base: &base::ActivityBase,
            k: i128,
        ) -> Result<(Vec<(gomory::Var, i128)>, i128, exact::Derivation), gomory::Skip> {
            let overflow = || gomory::Skip::OverflowRound;
            let upper = self.upper.checked_mul(k).ok_or_else(overflow)?;
            let rounding = mir::Rounding::new(upper, self.divisor).ok_or(gomory::Skip::Window)?;
            let measured = self
                .terms
                .iter()
                .map(|(var, value, shift, integrality)| {
                    let scaled = value.checked_mul(k)?;
                    let rounded = match integrality {
                        core_column::Integrality::Integer => rounding.coefficient(scaled)?,
                        core_column::Integrality::Continuous => scaled.min(0),
                    };
                    Some((*var, rounded, *shift))
                })
                .collect::<Option<Vec<_>>>()
                .ok_or_else(overflow)?
                .into_iter()
                .filter(|(_, rounded, _)| *rounded != 0)
                .collect::<Vec<_>>();
            let right = rounding.right().ok_or_else(overflow)?;

            let restored = measured
                .iter()
                .map(|(var, rounded, shift)| {
                    let (value, constant) = shift.restore(*rounded)?;
                    Some((Gmi::columns(base, *var, value)?, constant))
                })
                .collect::<Option<Vec<_>>>()
                .ok_or_else(overflow)?;
            let row_right = restored
                .iter()
                .try_fold(right, |right, (_, constant)| right.checked_sub(*constant))
                .ok_or_else(overflow)?;
            let row = exact::Derivation::new(
                restored.into_iter().flat_map(|(terms, _)| terms),
                row_right,
            )
            .ok_or_else(overflow)?;

            Ok((
                measured
                    .into_iter()
                    .map(|(var, rounded, _)| (var, rounded))
                    .collect(),
                right,
                row,
            ))
        }

        pub(crate) fn columns(
            base: &base::ActivityBase,
            var: gomory::Var,
            value: i128,
        ) -> Option<Vec<(column::Id, i128)>> {
            match var {
                gomory::Var::Column(id) => Some(vec![(id, value)]),
                gomory::Var::Activity(row) => {
                    let activity = base.activity(row)?;
                    let divisor = activity.divisor();
                    activity
                        .terms()
                        .iter()
                        .map(|(id, coefficient)| {
                            if coefficient.checked_rem(divisor)? != 0 {
                                return None;
                            }
                            let reduced = coefficient.checked_div(divisor)?;
                            Some((*id, value.checked_mul(i128::from(reduced))?))
                        })
                        .collect()
                }
            }
        }
    }
}
pub(crate) mod transformed {
    //! Complemented mixed-integer rounding transformation.
    //!
    //! # References
    //!
    //! - Hugues Marchand, Laurence A. Wolsey (2001). Aggregation and mixed integer rounding to solve MIPs. Operations Research 49(3):363-371.
    //! - Kati Wolter (2006). Implementation of Cutting Plane Separators for Mixed Integer Programs. Diplomarbeit, Technische Universität Berlin.

    use std::collections::BTreeMap;

    use crate::cut::{exact, mir};
    use crate::lp::structure::vub;
    use crate::lp::{boxes, column, map, vertex};
    use crate::model::column as core_column;

    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct Transformed {
        integers: Vec<mir::Integer>,
        slacks: Vec<mir::Slack>,
        upper: i128,
    }

    impl Transformed {
        pub(crate) fn new(
            base: &exact::Derivation,
            map: &map::Map,
            boxes: &boxes::Boxes,
            vubs: &vub::Vubs,
            point: &vertex::Vertex,
        ) -> Option<Transformed> {
            let mut integers: BTreeMap<column::Id, i128> = BTreeMap::new();
            let mut slacks = Vec::new();
            let mut upper = base.upper();

            for (id, coefficient) in base.terms() {
                let range = boxes.column(id)?;
                let (lower_side, upper_side) = boxes.column_sides(id)?;
                let steering = boxes.column_steering(id);
                let usable_lower =
                    !steering.lower && matches!(lower_side, core_column::Side::Finite(_));
                let usable_upper =
                    !steering.upper && matches!(upper_side, core_column::Side::Finite(_));
                let value = point.value(id);
                let substituted = vubs.of(id).filter(|vub| {
                    let room = vub.factor() as f64 * point.value(vub.binary()) - value;
                    let bound_room = match (usable_lower, usable_upper) {
                        (true, true) => {
                            (value - range.lower() as f64).min(range.upper() as f64 - value)
                        }
                        (true, false) => value - range.lower() as f64,
                        (false, true) => range.upper() as f64 - value,
                        (false, false) => f64::INFINITY,
                    };
                    room < bound_room
                });

                match (map.integrality(id)?, substituted) {
                    (
                        core_column::Integrality::Integer | core_column::Integrality::Continuous,
                        Some(vub),
                    ) => {
                        let binary = integers.entry(vub.binary()).or_insert(0);
                        *binary = binary.checked_add(coefficient.checked_mul(vub.factor())?)?;
                        if coefficient > 0 {
                            slacks.push(mir::Slack::new(
                                -coefficient,
                                mir::Origin::Vub { column: id, vub },
                            ));
                        }
                    }
                    (core_column::Integrality::Integer, None) => {
                        let entry = integers.entry(id).or_insert(0);
                        *entry = entry.checked_add(coefficient)?;
                    }
                    (core_column::Integrality::Continuous, None) => {
                        let shift = match (usable_lower, usable_upper) {
                            (true, true) => mir::Shift::nearer(range.lower(), range.upper(), value),
                            (true, false) => mir::Shift::Lower(range.lower()),
                            (false, true) => mir::Shift::Upper(range.upper()),
                            (false, false) => return None,
                        };
                        let (shifted, constant) = shift.apply(coefficient)?;
                        upper = upper.checked_sub(constant)?;
                        if shifted < 0 {
                            slacks.push(mir::Slack::new(
                                shifted,
                                mir::Origin::Bound { column: id, shift },
                            ));
                        }
                    }
                }
            }

            let integers = integers
                .into_iter()
                .filter(|(_, coefficient)| *coefficient != 0)
                .map(|(id, coefficient)| {
                    let (lower_side, upper_side) = boxes.column_sides(id)?;
                    let steering = boxes.column_steering(id);
                    let lower = match (!steering.lower, lower_side) {
                        (true, core_column::Side::Finite(lower)) => Some(lower),
                        _ => None,
                    };
                    let upper = match (!steering.upper, upper_side) {
                        (true, core_column::Side::Finite(upper)) => Some(upper),
                        _ => None,
                    };
                    mir::Integer::new(id, lower, upper, coefficient, point.value(id))
                })
                .collect::<Option<Vec<_>>>()?;

            Some(Transformed {
                integers,
                slacks,
                upper,
            })
        }

        pub(crate) fn integers(&self) -> &[mir::Integer] {
            &self.integers
        }

        pub(crate) fn slacks(&self) -> &[mir::Slack] {
            &self.slacks
        }

        pub(crate) fn upper(&self) -> i128 {
            self.upper
        }

        pub(crate) fn shifted_upper(&self) -> Option<i128> {
            self.integers.iter().try_fold(self.upper, |acc, integer| {
                acc.checked_sub(integer.shifted()?.1)
            })
        }

        pub(crate) fn complemented(&self, column: column::Id) -> Option<Transformed> {
            let mut changed = false;
            let integers = self
                .integers
                .iter()
                .map(|integer| match integer.column() == column {
                    true => {
                        changed = true;
                        integer.complemented()
                    }
                    false => Some(*integer),
                })
                .collect::<Option<Vec<_>>>()?;

            changed.then(|| Transformed {
                integers,
                ..self.clone()
            })
        }

        pub(crate) fn rounded(&self, divisor: i128, scale: i128) -> Option<exact::Derivation> {
            let shifted = self
                .integers
                .iter()
                .map(|integer| Some((integer, integer.shifted()?)))
                .collect::<Option<Vec<_>>>()?;
            let upper = shifted
                .iter()
                .try_fold(self.upper, |upper, (_, (_, constant))| {
                    upper.checked_sub(*constant)
                })?
                .checked_mul(scale)?;
            let rounding = mir::Rounding::new(upper, divisor)?;

            let restored = shifted
                .iter()
                .map(|(integer, (coefficient, _))| {
                    let rounded = rounding.coefficient(coefficient.checked_mul(scale)?)?;
                    let (value, constant) = integer.shift().restore(rounded)?;
                    Some((vec![(integer.column(), value)], constant))
                })
                .chain(self.slacks.iter().map(|slack| {
                    slack
                        .origin()
                        .restore(slack.coefficient().checked_mul(scale)?)
                }))
                .collect::<Option<Vec<_>>>()?;
            let right = restored
                .iter()
                .try_fold(rounding.right()?, |right, (_, constant)| {
                    right.checked_sub(*constant)
                })?;

            exact::Derivation::new(restored.into_iter().flat_map(|(terms, _)| terms), right)
        }
    }
}

pub(crate) mod aggregate {
    //! LP-guided exact `i128` multi-row aggregation cancelling unbounded or slack continuous columns.

    use std::cmp::Ordering;
    use std::collections::BTreeMap;

    use crate::cut::exact;
    use crate::lp::structure::vub;
    use crate::lp::{boxes, column, map, vertex};
    use crate::model::column as core_column;

    const MAX_AGGR_STEPS: usize = 3;
    const MAX_AGGR_LEN: usize = 256;
    const MAX_AGGR_PARTNERS: usize = 2;
    const MAX_PER_COLUMN_PARTNERS: usize = 8;
    const MAX_AGGR_DERIVED: usize = 64;
    const MAX_BOUNDED_AGGR_LEN: usize = 32;
    const TIGHT_SLACK: f64 = 1e-4;
    const BOUND_DIST_EPS: f64 = 0.05;

    #[derive(Clone, Copy, Debug)]
    struct Partner {
        index: usize,
        coeff: i128,
        slack: f64,
        bad_continuous: usize,
        len: usize,
    }

    #[derive(Clone, Copy, Debug)]
    struct Target {
        column: column::Id,
        coeff: i128,
        penalty: f64,
        unbounded: bool,
    }

    pub(crate) fn collect(
        bases: &[exact::Derivation],
        map: &map::Map,
        boxes: &boxes::Boxes,
        vubs: &vub::Vubs,
        point: &vertex::Vertex,
    ) -> (Vec<exact::Derivation>, u64) {
        let mut index: BTreeMap<column::Id, Vec<Partner>> = BTreeMap::new();
        let mut touched: u64 = 0;

        for (base_idx, base) in bases.iter().enumerate() {
            if base.is_empty() || base.len() > MAX_AGGR_LEN {
                continue;
            }
            touched = touched.saturating_add(base.len() as u64);
            let activity: f64 = base
                .terms()
                .map(|(id, value)| value as f64 * point.value(id))
                .sum();
            let slack = (base.upper() as f64 - activity).max(0.0);
            if !slack.is_finite() || slack >= TIGHT_SLACK {
                continue;
            }
            let bad_continuous = base
                .terms()
                .filter(|(id, coeff)| {
                    map.integrality(*id) == Some(core_column::Integrality::Continuous)
                        && target_penalty(*id, *coeff, boxes, vubs, point).is_some()
                })
                .count();
            for (col, coeff) in base.terms() {
                if map.integrality(col) == Some(core_column::Integrality::Continuous) {
                    index.entry(col).or_default().push(Partner {
                        index: base_idx,
                        coeff,
                        slack,
                        bad_continuous,
                        len: base.len(),
                    });
                }
            }
        }

        for partners in index.values_mut() {
            partners.sort_by(|left, right| {
                left.bad_continuous
                    .cmp(&right.bad_continuous)
                    .then_with(|| left.slack.total_cmp(&right.slack))
                    .then_with(|| left.len.cmp(&right.len))
                    .then_with(|| left.index.cmp(&right.index))
            });
            partners.truncate(MAX_PER_COLUMN_PARTNERS);
        }

        let mut derived: Vec<exact::Derivation> = Vec::new();
        for base in bases {
            if derived.len() >= MAX_AGGR_DERIVED {
                break;
            }
            if base.is_empty() || base.len() > MAX_AGGR_LEN {
                continue;
            }
            let initial_unbounded = has_unbounded(base, map, boxes, vubs, point);
            let initial_bad = count_bad(base, map, boxes, vubs, point);
            if !initial_unbounded && (initial_bad == 0 || base.len() > MAX_BOUNDED_AGGR_LEN) {
                continue;
            }
            let mut current = base.clone();
            let mut best_overall: Option<(usize, exact::Derivation)> = None;
            for _step in 0..MAX_AGGR_STEPS {
                let Some(target) = pick_target(&current, map, boxes, vubs, point) else {
                    break;
                };
                let Some(partners) = index.get(&target.column) else {
                    break;
                };
                let mut best_next: Option<(usize, exact::Derivation)> = None;
                let mut tried = 0_usize;
                for partner in partners {
                    if tried >= MAX_AGGR_PARTNERS {
                        break;
                    }
                    // Only combine with opposite-sign coefficients so both multipliers are > 0.
                    if partner.coeff.signum() == target.coeff.signum() {
                        continue;
                    }
                    let Some(other) = bases.get(partner.index) else {
                        continue;
                    };
                    let Some(next) =
                        cancel(&current, other, target.column, target.coeff, partner.coeff)
                    else {
                        continue;
                    };
                    if next.is_empty() || next.len() > MAX_AGGR_LEN {
                        continue;
                    }
                    tried += 1;
                    touched = touched.saturating_add(next.len() as u64);
                    let remaining_bad = count_bad(&next, map, boxes, vubs, point);
                    let better = match &best_next {
                        None => true,
                        Some((best_bad, best_deriv)) => {
                            (remaining_bad, next.len()) < (*best_bad, best_deriv.len())
                        }
                    };
                    if better {
                        best_next = Some((remaining_bad, next));
                    }
                }
                let Some((remaining_bad, next)) = best_next else {
                    break;
                };
                let unbounded_left = has_unbounded(&next, map, boxes, vubs, point);
                if !unbounded_left
                    && (initial_unbounded
                        || (remaining_bad == 0 && next.len() <= MAX_BOUNDED_AGGR_LEN))
                {
                    let replace = match &best_overall {
                        None => true,
                        Some((prev_bad, prev_deriv)) => {
                            (remaining_bad, next.len()) < (*prev_bad, prev_deriv.len())
                        }
                    };
                    if replace {
                        best_overall = Some((remaining_bad, next.clone()));
                    }
                }
                current = next;
                if remaining_bad == 0 && !unbounded_left {
                    break;
                }
            }
            if let Some((_, best_deriv)) = best_overall {
                derived.push(best_deriv);
            }
        }

        (derived, touched)
    }

    fn cancel(
        current: &exact::Derivation,
        partner: &exact::Derivation,
        column: column::Id,
        a_cur: i128,
        a_part: i128,
    ) -> Option<exact::Derivation> {
        let g_u128 = milp_exact::integer::gcd_i128(a_cur, a_part);
        let g = i128::try_from(g_u128).ok()?;
        if g <= 0 {
            return None;
        }
        let m_cur = a_part.checked_abs()? / g;
        let m_part = a_cur.checked_abs()? / g;
        if m_cur <= 0 || m_part <= 0 {
            return None;
        }
        let next = current.scale(m_cur)?.plus(partner, m_part)?;
        (next.coefficient(column) == 0).then_some(next)
    }

    fn target_penalty(
        id: column::Id,
        coefficient: i128,
        boxes: &boxes::Boxes,
        vubs: &vub::Vubs,
        point: &vertex::Vertex,
    ) -> Option<(f64, bool)> {
        let range = boxes.column(id)?;
        let (lower_side, upper_side) = boxes.column_sides(id)?;
        let steering = boxes.column_steering(id);
        let usable_lower = !steering.lower && matches!(lower_side, core_column::Side::Finite(_));
        let usable_upper = !steering.upper && matches!(upper_side, core_column::Side::Finite(_));
        let value = point.value(id);
        let bound_room = match (usable_lower, usable_upper) {
            (true, true) => (value - range.lower() as f64).min(range.upper() as f64 - value),
            (true, false) => value - range.lower() as f64,
            (false, true) => range.upper() as f64 - value,
            (false, false) => f64::INFINITY,
        };
        if let Some(vub) = vubs.of(id) {
            let room = vub.factor() as f64 * point.value(vub.binary()) - value;
            if room < bound_room {
                return None;
            }
        }
        let mag = coefficient.unsigned_abs() as f64;
        match (usable_lower, usable_upper) {
            (false, false) => Some((mag * 1e18, true)),
            _ => {
                let dist = bound_room.max(0.0);
                let shifted_neg = match (usable_lower, usable_upper) {
                    (true, true) => {
                        let nearer_lower =
                            value - range.lower() as f64 <= range.upper() as f64 - value;
                        (nearer_lower && coefficient < 0) || (!nearer_lower && coefficient > 0)
                    }
                    (true, false) => coefficient < 0,
                    (false, true) => coefficient > 0,
                    (false, false) => true,
                };
                (shifted_neg && dist > BOUND_DIST_EPS).then_some((mag * dist, false))
            }
        }
    }

    fn pick_target(
        derivation: &exact::Derivation,
        map: &map::Map,
        boxes: &boxes::Boxes,
        vubs: &vub::Vubs,
        point: &vertex::Vertex,
    ) -> Option<Target> {
        derivation
            .terms()
            .filter_map(|(col, coeff)| {
                if map.integrality(col) != Some(core_column::Integrality::Continuous) {
                    return None;
                }
                let (penalty, unbounded) = target_penalty(col, coeff, boxes, vubs, point)?;
                Some(Target {
                    column: col,
                    coeff,
                    penalty,
                    unbounded,
                })
            })
            .max_by(|left, right| {
                left.unbounded.cmp(&right.unbounded).then_with(|| {
                    match left.penalty.total_cmp(&right.penalty) {
                        Ordering::Equal => right.column.cmp(&left.column),
                        other => other,
                    }
                })
            })
    }

    fn count_bad(
        derivation: &exact::Derivation,
        map: &map::Map,
        boxes: &boxes::Boxes,
        vubs: &vub::Vubs,
        point: &vertex::Vertex,
    ) -> usize {
        derivation
            .terms()
            .filter(|(col, coeff)| {
                map.integrality(*col) == Some(core_column::Integrality::Continuous)
                    && target_penalty(*col, *coeff, boxes, vubs, point).is_some()
            })
            .count()
    }

    fn has_unbounded(
        derivation: &exact::Derivation,
        map: &map::Map,
        boxes: &boxes::Boxes,
        vubs: &vub::Vubs,
        point: &vertex::Vertex,
    ) -> bool {
        derivation.terms().any(|(col, coeff)| {
            map.integrality(col) == Some(core_column::Integrality::Continuous)
                && target_penalty(col, coeff, boxes, vubs, point)
                    .is_some_and(|(_, unbounded)| unbounded)
        })
    }
}

use std::cmp::Ordering;
use std::collections::BTreeSet;

use crate::cut::{self, exact, separation, strong_cg};
use crate::lp::structure::vub;
use crate::lp::{boxes, column, map, vertex};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Cmir<'a> {
    map: &'a map::Map,
    boxes: &'a boxes::Boxes,
    vubs: &'a vub::Vubs,
    point: &'a vertex::Vertex,
}

impl<'a> Cmir<'a> {
    pub(crate) const DIVISORS: usize = 24;
    pub(crate) const COMPLEMENTS: usize = 16;
    pub(crate) const MAX_DYNAMISM: u128 = 1_000_000;
    const MIN_EFFICACY: f64 = 1e-6;
    const FLIP_WINDOW_DENOM: i128 = 100;
    const RECOVERY_FLIPS: usize = 4;
    const COMPLEMENT_PASSES: usize = 2;

    pub(crate) fn new(
        map: &'a map::Map,
        boxes: &'a boxes::Boxes,
        vubs: &'a vub::Vubs,
        point: &'a vertex::Vertex,
    ) -> Cmir<'a> {
        Cmir {
            map,
            boxes,
            vubs,
            point,
        }
    }

    pub(crate) fn separate(&self, bases: &[exact::Derivation]) -> separation::Separated {
        let mut touched = bases.iter().map(|base| base.len() as u64).sum::<u64>();
        let (aggregated, aggr_touched) =
            aggregate::collect(bases, self.map, self.boxes, self.vubs, self.point);
        touched = touched.saturating_add(aggr_touched);

        let mut seen: BTreeSet<(Vec<(column::Id, i64)>, i64)> = BTreeSet::new();
        let mut cuts: Vec<cut::Cut> = Vec::new();
        for base in bases.iter().chain(aggregated.iter()) {
            let Some(transformed) =
                transformed::Transformed::new(base, self.map, self.boxes, self.vubs, self.point)
            else {
                continue;
            };
            if let Some(cut) = self.best(&transformed) {
                touched = touched.saturating_add((base.len() as u64).saturating_mul(48));
                if seen.insert((cut.terms().to_vec(), cut.upper())) {
                    cuts.push(cut);
                }
            }
        }

        separation::Separated::new(cuts, touched)
    }

    fn best(&self, transformed: &transformed::Transformed) -> Option<cut::Cut> {
        let divisors = stratified_divisors(transformed.integers(), Cmir::DIVISORS);
        let mut best: Option<(transformed::Transformed, i128, i128, cut::Cut)> = None;
        let recovery_flips = ordered_recovery_flips(transformed.integers(), Cmir::RECOVERY_FLIPS);

        for divisor in divisors {
            for scale in [1_i128, 2, 4, 8] {
                if let Some(cut) = self.cut(transformed, divisor, scale) {
                    let replace = match &best {
                        None => true,
                        Some((_, _, _, prev)) => self.compare(&cut, prev) == Ordering::Greater,
                    };
                    if replace {
                        best = Some((transformed.clone(), divisor, scale, cut));
                    }
                }
                if let Some(flipped) =
                    self.recover_for_divisor(transformed, divisor, scale, &recovery_flips)
                    && let Some(cut) = self.cut(&flipped, divisor, scale)
                {
                    let replace = match &best {
                        None => true,
                        Some((_, _, _, prev)) => self.compare(&cut, prev) == Ordering::Greater,
                    };
                    if replace {
                        best = Some((flipped, divisor, scale, cut));
                    }
                }
            }
        }

        let (mut current, divisor, scale, mut best_cut) = best?;
        let mut candidates: Vec<column::Id> =
            ordered_complement_columns(current.integers(), Cmir::COMPLEMENTS);
        for _pass in 0..Cmir::COMPLEMENT_PASSES {
            let mut improved = false;
            for &col in &candidates {
                let Some(flipped) = current.complemented(col) else {
                    continue;
                };
                if let Some(candidate) = self.cut(&flipped, divisor, scale)
                    && self.compare(&candidate, &best_cut) == Ordering::Greater
                {
                    current = flipped;
                    best_cut = candidate;
                    improved = true;
                }
            }
            if !improved {
                break;
            }
            candidates = ordered_complement_columns(current.integers(), Cmir::COMPLEMENTS);
        }

        let efficacy = best_cut.efficacy(self.point);
        (efficacy.is_finite() && efficacy >= Cmir::MIN_EFFICACY).then_some(best_cut)
    }

    fn recover_for_divisor(
        &self,
        transformed: &transformed::Transformed,
        divisor: i128,
        scale: i128,
        recovery_flips: &[column::Id],
    ) -> Option<transformed::Transformed> {
        let upper = transformed.shifted_upper()?.checked_mul(scale)?;
        if in_active_window(upper, divisor, Cmir::FLIP_WINDOW_DENOM) {
            return None;
        }
        for &col in recovery_flips {
            let Some(flipped) = transformed.complemented(col) else {
                continue;
            };
            let Some(flipped_upper) = flipped.shifted_upper().and_then(|u| u.checked_mul(scale))
            else {
                continue;
            };
            if in_active_window(flipped_upper, divisor, Cmir::FLIP_WINDOW_DENOM) {
                return Some(flipped);
            }
        }
        None
    }

    fn cut(
        &self,
        transformed: &transformed::Transformed,
        divisor: i128,
        scale: i128,
    ) -> Option<cut::Cut> {
        let mir_cut = transformed
            .rounded(divisor, scale)
            .and_then(|derived| self.finish_cut(derived, true));
        let cg_cut = if transformed.slacks().is_empty() {
            divisor
                .checked_mul(scale)
                .and_then(|eff_div| strong_cg::strengthen_transformed(transformed, eff_div))
                .and_then(|derived| self.finish_cut(derived, false))
        } else {
            None
        };

        match (mir_cut, cg_cut) {
            (Some(left), Some(right)) => match self.compare(&left, &right) {
                Ordering::Less => Some(right),
                _ => Some(left),
            },
            (Some(cut), None) | (None, Some(cut)) => Some(cut),
            (None, None) => None,
        }
    }

    fn finish_cut(&self, derived: exact::Derivation, allow_relaxed: bool) -> Option<cut::Cut> {
        let (cut, relaxed) = match derived.cut(cut::Family::Mir, self.map, self.boxes) {
            Some(cut) => (cut, false),
            None if allow_relaxed => (
                derived.relaxed_cut(
                    cut::Family::Mir,
                    self.map,
                    self.boxes,
                    self.point,
                    1_i128 << 24,
                )?,
                true,
            ),
            None => return None,
        };
        if relaxed && !admits_dynamism(&cut, Cmir::MAX_DYNAMISM) {
            return None;
        }
        let efficacy = cut.efficacy(self.point);
        (efficacy.is_finite() && efficacy > Cmir::MIN_EFFICACY).then_some(cut)
    }

    fn compare(&self, left: &cut::Cut, right: &cut::Cut) -> Ordering {
        left.efficacy(self.point)
            .total_cmp(&right.efficacy(self.point))
    }
}

pub(crate) fn in_active_window(upper: i128, divisor: i128, window_denom: i128) -> bool {
    if divisor <= 1 {
        return false;
    }
    let rem = upper.rem_euclid(divisor);
    if rem <= 0 {
        return false;
    }
    let keep = divisor - rem;
    rem.checked_mul(window_denom)
        .is_some_and(|lhs| lhs >= divisor)
        && keep
            .checked_mul(window_denom)
            .is_some_and(|lhs| lhs >= divisor)
}

pub(crate) fn stratified_divisors(integers: &[Integer], max_count: usize) -> Vec<i128> {
    let mut interior: Vec<i128> = integers
        .iter()
        .filter(|integer| integer.interior())
        .filter_map(Integer::magnitude)
        .filter(|mag| *mag > 1)
        .collect();
    interior.sort_unstable();
    interior.dedup();

    let mut all: Vec<i128> = if interior.is_empty() {
        let mut boundary: Vec<i128> = integers
            .iter()
            .filter(|integer| integer.complementable())
            .filter_map(Integer::magnitude)
            .filter(|mag| *mag > 1)
            .collect();
        boundary.sort_unstable();
        boundary.dedup();
        boundary
    } else {
        interior
    };

    // Deduplicate magnitudes within 1% relative tolerance while keeping smallest and largest.
    let mut deduped: Vec<i128> = Vec::with_capacity(all.len());
    for value in all.drain(..) {
        let keep = match deduped.last() {
            None => true,
            Some(&prev) => prev
                .checked_mul(101)
                .is_some_and(|bound| value.saturating_mul(100) > bound),
        };
        if keep {
            deduped.push(value);
        }
    }
    if deduped.len() <= max_count || max_count <= 1 {
        deduped.truncate(max_count);
        return deduped;
    }

    // Always retain the top-8 largest interior magnitudes alongside stratified smaller divisors.
    let top_keep = 8.min(max_count).min(deduped.len());
    let lower_len = deduped.len().saturating_sub(top_keep);
    let lower_cap = max_count.saturating_sub(top_keep);
    let mut selected = Vec::with_capacity(max_count);
    if lower_cap > 0 && lower_len > 0 {
        if lower_len <= lower_cap || lower_cap == 1 {
            selected.extend(deduped.iter().take(lower_cap.min(lower_len)).copied());
        } else {
            for i in 0..lower_cap {
                let idx = i * (lower_len - 1) / (lower_cap - 1);
                if let Some(&val) = deduped.get(idx) {
                    selected.push(val);
                }
            }
        }
    }
    selected.extend(deduped.iter().skip(lower_len).copied());
    selected.dedup();
    selected
}

pub(crate) fn ordered_recovery_flips(integers: &[Integer], limit: usize) -> Vec<column::Id> {
    let mut candidates: Vec<&Integer> = integers
        .iter()
        .filter(|integer| integer.complementable())
        .collect();
    candidates.sort_by(|left, right| {
        let left_range = left.range().unwrap_or(f64::INFINITY);
        let right_range = right.range().unwrap_or(f64::INFINITY);
        left_range
            .total_cmp(&right_range)
            .then_with(|| right.distance().total_cmp(&left.distance()))
            .then_with(|| left.column().cmp(&right.column()))
    });
    candidates
        .into_iter()
        .take(limit)
        .map(Integer::column)
        .collect()
}

pub(crate) fn ordered_complement_columns(integers: &[Integer], limit: usize) -> Vec<column::Id> {
    let mut candidates: Vec<&Integer> = integers
        .iter()
        .filter(|integer| integer.complementable())
        .collect();
    candidates.sort_by(|left, right| {
        let share = |integer: &&Integer| {
            integer
                .range()
                .filter(|range| *range > 0.0)
                .map_or(0.0, |range| integer.distance() / range)
        };
        right
            .interior()
            .cmp(&left.interior())
            .then_with(|| share(right).total_cmp(&share(left)))
            .then_with(|| left.column().cmp(&right.column()))
    });
    candidates
        .into_iter()
        .take(limit)
        .map(Integer::column)
        .collect()
}

pub(crate) fn admits_dynamism(cut: &cut::Cut, max_dynamism: u128) -> bool {
    let (smallest, largest) = cut
        .terms()
        .iter()
        .map(|(_, value)| u128::from(value.unsigned_abs()))
        .fold((u128::MAX, 0_u128), |(small, large), value| {
            (small.min(value), large.max(value))
        });

    smallest > 0 && smallest != u128::MAX && largest <= smallest.saturating_mul(max_dynamism)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Integer {
    column: column::Id,
    lower: Option<i64>,
    upper: Option<i64>,
    shift: Shift,
    coefficient: i128,
    value: f64,
}

impl Integer {
    pub(crate) fn new(
        column: column::Id,
        lower: Option<i64>,
        upper: Option<i64>,
        coefficient: i128,
        point: f64,
    ) -> Option<Integer> {
        let shift = match (lower, upper) {
            (Some(lower), Some(upper)) => Shift::nearer(lower, upper, point),
            (Some(lower), None) => Shift::Lower(lower),
            (None, Some(upper)) => Shift::Upper(upper),
            (None, None) => return None,
        };

        Some(Integer {
            column,
            lower,
            upper,
            shift,
            coefficient,
            value: point,
        })
    }

    pub(crate) fn column(&self) -> column::Id {
        self.column
    }

    pub(crate) fn shift(&self) -> Shift {
        self.shift
    }

    pub(crate) fn complementable(&self) -> bool {
        self.lower.is_some() && self.upper.is_some()
    }

    pub(crate) fn complemented(self) -> Option<Integer> {
        Some(Integer {
            shift: self.shift.flipped(self.lower?, self.upper?),
            ..self
        })
    }

    pub(crate) fn shifted(&self) -> Option<(i128, i128)> {
        self.shift.apply(self.coefficient)
    }

    pub(crate) fn magnitude(&self) -> Option<i128> {
        self.coefficient.checked_abs()
    }

    pub(crate) fn distance(&self) -> f64 {
        self.shift.distance(self.value)
    }

    pub(crate) fn range(&self) -> Option<f64> {
        Some(self.upper? as f64 - self.lower? as f64)
    }

    pub(crate) fn interior(&self) -> bool {
        let distance = self.distance();
        match (self.lower, self.upper) {
            (Some(lower), Some(upper)) => {
                distance > 1e-6 && distance < (upper as f64 - lower as f64) - 1e-6
            }
            (Some(_), None) | (None, Some(_)) => distance > 1e-6,
            (None, None) => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Origin {
    Bound { column: column::Id, shift: Shift },
    Vub { column: column::Id, vub: vub::Vub },
}

impl Origin {
    pub(crate) fn restore(self, coefficient: i128) -> Option<(Vec<(column::Id, i128)>, i128)> {
        match self {
            Origin::Bound { column, shift } => {
                let (value, constant) = shift.restore(coefficient)?;
                Some((vec![(column, value)], constant))
            }
            Origin::Vub { column, vub } => Some((
                vec![
                    (vub.binary(), coefficient.checked_mul(vub.factor())?),
                    (column, coefficient.checked_neg()?),
                ],
                0,
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Rounding {
    divisor: i128,
    remainder: i128,
    quotient: i128,
}

impl Rounding {
    pub(crate) fn new(upper: i128, divisor: i128) -> Option<Rounding> {
        if divisor <= 0 {
            return None;
        }
        let remainder = upper.rem_euclid(divisor);
        if remainder == 0 {
            return None;
        }

        Some(Rounding {
            divisor,
            remainder,
            quotient: upper.div_euclid(divisor),
        })
    }

    pub(crate) fn keep(&self) -> i128 {
        self.divisor - self.remainder
    }

    pub(crate) fn coefficient(&self, coefficient: i128) -> Option<i128> {
        coefficient
            .div_euclid(self.divisor)
            .checked_mul(self.keep())?
            .checked_add((coefficient.rem_euclid(self.divisor) - self.remainder).max(0))
    }

    pub(crate) fn right(&self) -> Option<i128> {
        self.quotient.checked_mul(self.keep())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shift {
    Lower(i64),
    Upper(i64),
}

impl Shift {
    pub(crate) fn nearer(lower: i64, upper: i64, value: f64) -> Shift {
        match value - lower as f64 <= upper as f64 - value {
            true => Shift::Lower(lower),
            false => Shift::Upper(upper),
        }
    }

    pub(crate) fn flipped(self, lower: i64, upper: i64) -> Shift {
        match self {
            Shift::Lower(_) => Shift::Upper(upper),
            Shift::Upper(_) => Shift::Lower(lower),
        }
    }

    pub(crate) fn distance(self, value: f64) -> f64 {
        match self {
            Shift::Lower(lower) => value - lower as f64,
            Shift::Upper(upper) => upper as f64 - value,
        }
    }

    pub(crate) fn apply(self, coefficient: i128) -> Option<(i128, i128)> {
        match self {
            Shift::Lower(lower) => Some((coefficient, coefficient.checked_mul(i128::from(lower))?)),
            Shift::Upper(upper) => Some((
                coefficient.checked_neg()?,
                coefficient.checked_mul(i128::from(upper))?,
            )),
        }
    }

    pub(crate) fn restore(self, coefficient: i128) -> Option<(i128, i128)> {
        match self {
            Shift::Lower(lower) => Some((
                coefficient,
                coefficient.checked_mul(i128::from(lower))?.checked_neg()?,
            )),
            Shift::Upper(upper) => Some((
                coefficient.checked_neg()?,
                coefficient.checked_mul(i128::from(upper))?,
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Slack {
    coefficient: i128,
    origin: Origin,
}

impl Slack {
    pub(crate) fn new(coefficient: i128, origin: Origin) -> Slack {
        Slack {
            coefficient,
            origin,
        }
    }

    pub(crate) fn coefficient(&self) -> i128 {
        self.coefficient
    }

    pub(crate) fn origin(&self) -> Origin {
        self.origin
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use milp_simplex::row;

    use crate::cut::base;
    use crate::cut::exact;
    use crate::cut::fixture;
    use crate::lp::structure::{inequality, vub};
    use crate::lp::vertex;
    use crate::model::row as core_row;
    use crate::model::{column, level};

    const INTEGER: column::Integrality = column::Integrality::Integer;
    const CONTINUOUS: column::Integrality = column::Integrality::Continuous;

    // The bound each column gets from the program's rows, each read as its upper side, in order.
    fn detected(mixed: &fixture::Mixed) -> Vec<Option<vub::Vub>> {
        let lp = mixed.lp();
        let boxes = fixture::Mixed::boxes(&lp);
        let rows: Vec<inequality::Inequality> = (0..mixed.rows().len())
            .filter_map(|slot| {
                let derivation = exact::Derivation::of_recipe(
                    &base::BaseRecipe::row(core_row::Id::new(slot as u32), 1),
                    lp.formulation().problem(),
                    &boxes,
                )?;
                inequality::Inequality::new(derivation.terms(), derivation.upper())
            })
            .collect();
        let vubs = vub::Detection::new(lp.formulation(), level::Id::new(0), &boxes).run(&rows);

        (0..mixed.columns().len())
            .map(|slot| {
                let col = lp.formulation().column(column::Id::new(slot as u32));
                assert!(col.is_some());
                col.and_then(|col| vubs.of(col))
            })
            .collect()
    }

    // Every cut from the first row as an aggregation base, at its lower side, with the others read
    // for variable upper bounds, holds at every point of the program.
    fn only_valid_cuts(mixed: &fixture::Mixed, point: Vec<f64>) {
        let proposed = fixture::Proposed::new(BTreeMap::from([
            (
                base::BasePurpose::Aggregation,
                vec![base::BaseRecipe::row(core_row::Id::new(0), -1)],
            ),
            (
                base::BasePurpose::VubOrder,
                (1..mixed.rows().len())
                    .map(|slot| base::BaseRecipe::row(core_row::Id::new(slot as u32), 1))
                    .collect(),
            ),
        ]));
        let enumeration = fixture::Enumeration::new(mixed);
        assert!(enumeration.feasible());
        for cut in proposed.cuts(mixed, &vertex::Vertex::new(point)) {
            assert!(enumeration.cut(&cut).is_ok());
        }
    }

    // x1, x2 integer in [0, 2] and w1, w2 continuous in [0, 1], with x1 + x2 ≥ 3 and x_i − 2·w_i ≤ 0.
    // Taking w as binary substitutes both x at (1.5, 1.5, 0.75, 0.75), leaves −2·w1 − 2·w2 ≤ −3, and
    // rounding at divisor 2 gives w1 + w2 ≥ 2, which (2, 1, 1, 1/2) violates.
    #[test]
    fn a_bound_on_a_continuous_column_is_no_variable_upper_bound() {
        let mixed = fixture::Mixed::new(
            vec![
                (0, 2, INTEGER),
                (0, 2, INTEGER),
                (0, 1, CONTINUOUS),
                (0, 1, CONTINUOUS),
            ],
            vec![
                (vec![1, 1, 0, 0], row::Range::AtLeast(3)),
                (vec![1, 0, -2, 0], row::Range::AtMost(0)),
                (vec![0, 1, 0, -2], row::Range::AtMost(0)),
            ],
        );

        only_valid_cuts(&mixed, vec![1.5, 1.5, 0.75, 0.75]);
        assert_eq!(detected(&mixed), vec![None; 4]);
    }

    // The same bound over a continuous x: still no variable upper bound, since w is continuous.
    #[test]
    fn a_bound_between_continuous_columns_is_no_variable_upper_bound() {
        let mixed = fixture::Mixed::new(
            vec![(0, 2, CONTINUOUS), (0, 2, INTEGER), (0, 1, CONTINUOUS)],
            vec![
                (vec![1, 1, 0], row::Range::AtLeast(3)),
                (vec![1, 0, -2], row::Range::AtMost(0)),
            ],
        );

        only_valid_cuts(&mixed, vec![1.5, 1.5, 0.75]);
        assert_eq!(detected(&mixed), vec![None; 3]);
    }

    // Over an integer y in [0, 1]: x − 2·y ≤ 0 is a variable upper bound; x − 2·y ≤ 1 and
    // 2·x − 3·y ≤ 0 are not, nor is x − 2·y ≤ 0 once x may go below zero.
    #[test]
    fn only_a_unit_bound_with_a_zero_right_side_on_a_grounded_column_is_a_variable_upper_bound() {
        let program = |lower: i64, terms: Vec<i64>, upper: i64| {
            fixture::Mixed::new(
                vec![(0, 2, INTEGER), (lower, 2, INTEGER), (0, 1, INTEGER)],
                vec![
                    (vec![1, 1, 0], row::Range::AtLeast(3)),
                    (terms, row::Range::AtMost(upper)),
                ],
            )
        };
        let lp = program(0, vec![0, 1, -2], 0).lp();
        let binary_opt = lp.formulation().column(column::Id::new(2));
        assert!(binary_opt.is_some());
        let Some(binary) = binary_opt else {
            return;
        };

        assert_eq!(
            detected(&program(0, vec![0, 1, -2], 0)),
            vec![None, Some(vub::Vub::new(binary, 2)), None]
        );
        for mixed in [
            program(0, vec![0, 1, -2], 1),
            program(0, vec![0, 2, -3], 0),
            program(-1, vec![0, 1, -2], 0),
        ] {
            assert_eq!(detected(&mixed), vec![None; 3]);
            only_valid_cuts(&mixed, vec![1.5, 1.5, 0.75]);
        }
        only_valid_cuts(&program(0, vec![0, 1, -2], 0), vec![1.5, 1.5, 0.75]);
    }

    // Continuous variable upper bound: x continuous >= 0 with x <= 2*y (y binary), z integer >= 0,
    // and x + 2*z >= 3. Substituting x = 2*y - s into the >= 3 row yields the valid MIR cut y + z >= 2
    // violated by (x, z, y) = (1.0, 1.0, 0.5), even when x's upper bound is free in the column box.
    #[test]
    fn continuous_vub_and_free_ub_columns_produce_valid_mir_cuts() {
        let base = fixture::Mixed::new(
            vec![(0, 4, CONTINUOUS), (0, 4, INTEGER), (0, 1, INTEGER)],
            vec![
                (vec![1, 2, 0], row::Range::AtLeast(3)),
                (vec![1, 0, -2], row::Range::AtMost(0)),
            ],
        );
        let free_ub = base.freed(vec![(0, milp_simplex::bound::Side::Upper)]);
        let enumeration = fixture::Enumeration::new(&free_ub);
        assert!(enumeration.feasible());

        let proposed = fixture::Proposed::new(BTreeMap::from([
            (
                base::BasePurpose::Aggregation,
                vec![base::BaseRecipe::row(core_row::Id::new(0), -1)],
            ),
            (
                base::BasePurpose::VubOrder,
                vec![base::BaseRecipe::row(core_row::Id::new(1), 1)],
            ),
        ]));
        let point = vertex::Vertex::new(vec![1.0, 1.0, 0.5]);
        let cuts = proposed.cuts(&free_ub, &point);
        assert!(!cuts.is_empty());
        for cut in &cuts {
            assert!(enumeration.cut(cut).is_ok());
        }
        assert!(cuts.iter().any(|cut| cut.efficacy(&point) > 1e-6));
    }

    // One-sided free-ub integer and continuous columns: 2*x1 + 2*x2 - s >= 3 with upper-free boxes
    // shifts every variable from its finite lower bound 0 without complementing and separates (0.5, 1, 0).
    #[test]
    fn one_sided_free_ub_base_separates_valid_mir_cut() {
        let mixed = fixture::Mixed::new(
            vec![(0, 4, INTEGER), (0, 4, INTEGER), (0, 6, CONTINUOUS)],
            vec![(vec![2, 2, -1], row::Range::AtLeast(3))],
        )
        .freed(vec![
            (0, milp_simplex::bound::Side::Upper),
            (1, milp_simplex::bound::Side::Upper),
            (2, milp_simplex::bound::Side::Upper),
        ]);
        let enumeration = fixture::Enumeration::new(&mixed);
        assert!(enumeration.feasible());

        let proposed = fixture::Proposed::new(BTreeMap::from([(
            base::BasePurpose::Aggregation,
            vec![base::BaseRecipe::row(core_row::Id::new(0), -1)],
        )]));
        let point = vertex::Vertex::new(vec![0.5, 1.0, 0.0]);
        let cuts = proposed.cuts(&mixed, &point);
        assert!(!cuts.is_empty());
        for cut in &cuts {
            assert!(enumeration.cut(cut).is_ok());
        }
        assert!(cuts.iter().any(|cut| cut.efficacy(&point) > 1e-6));
    }

    #[test]
    fn i128_min_in_integer_magnitude_and_upper_shift_returns_none_without_overflow() {
        let lp = fixture::Mixed::new(vec![(0, 1, INTEGER)], vec![]).lp();
        let col_opt = lp.formulation().column(column::Id::new(0));
        assert!(col_opt.is_some());
        let Some(col) = col_opt else {
            return;
        };
        let integer = crate::cut::mir::Integer::new(col, None, Some(0), i128::MIN, 0.0);
        assert!(integer.is_some());
        let Some(integer) = integer else {
            return;
        };
        assert_eq!(integer.magnitude(), None);
        assert_eq!(integer.shifted(), None);

        let shift = crate::cut::mir::Shift::Upper(0);
        assert_eq!(shift.apply(i128::MIN), None);
        assert_eq!(shift.restore(i128::MIN), None);
    }

    #[test]
    fn aggregation_cancels_unbounded_continuous_column_and_separates_valid_cut() {
        let base = fixture::Mixed::new(
            vec![
                (0, 1, INTEGER),
                (0, 1, INTEGER),
                (0, 4, CONTINUOUS),
                (0, 1, INTEGER),
            ],
            vec![
                (vec![2, 2, -1, 0], row::Range::AtLeast(3)),
                (vec![0, 0, -1, 2], row::Range::AtMost(0)),
            ],
        );
        let free_ub = base.freed(vec![(2, milp_simplex::bound::Side::Upper)]);
        let enumeration = fixture::Enumeration::new(&free_ub);
        assert!(enumeration.feasible());

        // Base row 0 alone has continuous col 2 with free upper bound after negation, so single-row
        // MIR skips it; combining row 0 (negated) and row 1 cancels col 2 and separates (0.5, 1, 0, 0).
        let proposed = fixture::Proposed::new(BTreeMap::from([(
            base::BasePurpose::Aggregation,
            vec![
                base::BaseRecipe::row(core_row::Id::new(0), -1),
                base::BaseRecipe::row(core_row::Id::new(1), 1),
            ],
        )]));
        let point = vertex::Vertex::new(vec![0.5, 1.0, 0.0, 0.0]);
        let cuts = proposed.cuts(&free_ub, &point);
        assert!(!cuts.is_empty(), "expected aggregated MIR cut, got none");
        for cut in &cuts {
            assert!(enumeration.cut(cut).is_ok());
        }
        assert!(cuts.iter().any(|cut| cut.efficacy(&point) > 1e-6));
    }
}
