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

    const MAX_AGGR_STEPS: usize = 2;
    const MAX_AGGR_PARTNERS: usize = 2;
    const TIGHT_SLACK: f64 = 1e-4;
    const BOUND_DIST_EPS: f64 = 0.05;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum PartnerScope {
        Standard,
        UnboundedContinuousElimination,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum RowSense {
        Inequality,
        Equality,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum EliminationKind {
        Standard,
        AllContinuousEliminated,
    }

    #[derive(Clone, Copy, Debug)]
    struct Partner {
        index: usize,
        coeff: i128,
        slack: f64,
        bad_continuous: usize,
        continuous: usize,
        len: usize,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    enum TargetKind {
        Bounded,
        Unbounded,
    }

    #[derive(Clone, Copy, Debug)]
    struct Penalty {
        score: f64,
        kind: TargetKind,
    }

    #[derive(Clone, Copy, Debug)]
    struct Target {
        column: column::Id,
        coeff: i128,
        penalty: f64,
        kind: TargetKind,
    }

    fn single_pass_stats(
        derivation: &exact::Derivation,
        map: &map::Map,
        boxes: &boxes::Boxes,
        vubs: &vub::Vubs,
        point: &vertex::Vertex,
    ) -> Option<(f64, usize, usize, usize, bool)> {
        let mut activity = 0.0_f64;
        let mut free_count = 0_usize;
        let mut cont_count = 0_usize;
        let mut bad_continuous = 0_usize;
        let mut unbounded = false;
        for (id, coeff) in derivation.terms() {
            activity += coeff as f64 * point.value(id);
            if map.integrality(id) == Some(core_column::Integrality::Continuous) {
                cont_count = cont_count.saturating_add(1);
                if is_free_continuous(id, map, boxes) {
                    free_count = free_count.saturating_add(1);
                }
                if let Some(penalty) = target_penalty(id, coeff, boxes, vubs, point) {
                    bad_continuous = bad_continuous.saturating_add(1);
                    if penalty.kind == TargetKind::Unbounded {
                        unbounded = true;
                    }
                }
            }
        }
        let slack = (derivation.upper() as f64 - activity).max(0.0);
        slack
            .is_finite()
            .then_some((slack, free_count, cont_count, bad_continuous, unbounded))
    }

    #[derive(Clone, Debug, Default)]
    struct PartnerSide {
        pos: Vec<Partner>,
        neg: Vec<Partner>,
    }

    impl PartnerSide {
        fn sort(&mut self) {
            let cmp = |left: &Partner, right: &Partner| {
                left.bad_continuous
                    .cmp(&right.bad_continuous)
                    .then_with(|| left.slack.total_cmp(&right.slack))
                    .then_with(|| left.continuous.cmp(&right.continuous))
                    .then_with(|| left.len.cmp(&right.len))
                    .then_with(|| left.index.cmp(&right.index))
            };
            self.pos.sort_by(cmp);
            self.neg.sort_by(cmp);
        }

        fn opposite(&self, coeff: i128) -> &[Partner] {
            if coeff >= 0 { &self.neg } else { &self.pos }
        }
    }

    pub(crate) fn collect(
        bases: &[exact::Derivation],
        map: &map::Map,
        boxes: &boxes::Boxes,
        vubs: &vub::Vubs,
        point: &vertex::Vertex,
        entry_budget: u64,
    ) -> (Vec<(exact::Derivation, EliminationKind)>, u64) {
        if entry_budget == 0 {
            return (Vec::new(), 0);
        }
        let mut index: BTreeMap<column::Id, PartnerSide> = BTreeMap::new();
        let mut elim_index: BTreeMap<column::Id, PartnerSide> = BTreeMap::new();
        let mut touched: u64 = 0;

        let equality_bases = detect_equalities(bases);
        let mut ranked_bases: Vec<(bool, f64, usize, usize, usize, &exact::Derivation)> =
            Vec::new();

        for (base_idx, base) in bases.iter().enumerate() {
            if base.is_empty() {
                continue;
            }
            let Some((slack, free_count, cont_count, bad_continuous, initial_unbounded)) =
                single_pass_stats(base, map, boxes, vubs, point)
            else {
                continue;
            };
            let is_equality = equality_bases.get(base_idx).copied() == Some(RowSense::Equality);
            let is_elim = is_equality && free_count <= 1 && cont_count <= 1;
            if initial_unbounded || bad_continuous > 0 || (is_equality && cont_count > 0) {
                ranked_bases.push((
                    initial_unbounded,
                    slack,
                    bad_continuous,
                    base.len(),
                    base_idx,
                    base,
                ));
            }

            if slack >= TIGHT_SLACK || cont_count == 0 {
                continue;
            }
            for (col, coeff) in base.terms() {
                if map.integrality(col) == Some(core_column::Integrality::Continuous) {
                    let partner = Partner {
                        index: base_idx,
                        coeff,
                        slack,
                        bad_continuous,
                        continuous: cont_count,
                        len: base.len(),
                    };
                    let push = |side: &mut PartnerSide| {
                        if coeff >= 0 {
                            side.pos.push(partner);
                        } else {
                            side.neg.push(partner);
                        }
                    };
                    push(index.entry(col).or_default());
                    if is_elim {
                        push(elim_index.entry(col).or_default());
                    }
                }
            }
        }

        for partners in index.values_mut() {
            partners.sort();
        }
        for partners in elim_index.values_mut() {
            partners.sort();
        }
        ranked_bases.sort_by(|left, right| {
            right
                .0
                .cmp(&left.0)
                .then_with(|| left.1.total_cmp(&right.1))
                .then_with(|| left.2.cmp(&right.2))
                .then_with(|| left.3.cmp(&right.3))
                .then_with(|| left.4.cmp(&right.4))
        });

        let mut derived: Vec<(exact::Derivation, EliminationKind)> = Vec::new();
        for (processed, &(initial_unbounded, _, initial_bad, _, _, base)) in
            ranked_bases.iter().enumerate()
        {
            if processed > 0 && touched >= entry_budget {
                break;
            }
            if !initial_unbounded && initial_bad == 0 {
                continue;
            }
            if let Some(best_deriv) = aggregate_base(
                base,
                bases,
                &index,
                PartnerScope::Standard,
                (map, boxes, vubs, point),
                &mut touched,
            ) {
                let kind = match count_continuous(&best_deriv, map) == 0 {
                    true => EliminationKind::AllContinuousEliminated,
                    false => EliminationKind::Standard,
                };
                derived.push((best_deriv, kind));
            }
        }

        if !elim_index.is_empty() && touched < entry_budget {
            for &(_, _, _, _, _, base) in &ranked_bases {
                if touched >= entry_budget {
                    break;
                }
                let free = count_free_continuous(base, map, boxes);
                let cont = count_continuous(base, map);
                if free == 0 && cont < base.len() {
                    continue;
                }
                if let Some(best_deriv) = aggregate_base(
                    base,
                    bases,
                    &elim_index,
                    PartnerScope::UnboundedContinuousElimination,
                    (map, boxes, vubs, point),
                    &mut touched,
                ) {
                    let kind = match count_continuous(&best_deriv, map) == 0 {
                        true => EliminationKind::AllContinuousEliminated,
                        false => EliminationKind::Standard,
                    };
                    derived.push((best_deriv, kind));
                }
            }
        }

        (derived, touched)
    }

    fn aggregate_base(
        base: &exact::Derivation,
        bases: &[exact::Derivation],
        index: &BTreeMap<column::Id, PartnerSide>,
        scope: PartnerScope,
        (map, boxes, vubs, point): (&map::Map, &boxes::Boxes, &vub::Vubs, &vertex::Vertex),
        touched: &mut u64,
    ) -> Option<exact::Derivation> {
        let initial_unbounded = has_unbounded(base, map, boxes, vubs, point);
        let mut current = base.clone();
        let mut best_overall: Option<(usize, exact::Derivation)> = None;

        for _step in 0..MAX_AGGR_STEPS {
            let target = match scope {
                PartnerScope::Standard => pick_target(&current, map, boxes, vubs, point),
                PartnerScope::UnboundedContinuousElimination => {
                    pick_target(&current, map, boxes, vubs, point)
                        .or_else(|| pick_free_continuous(&current, map, boxes, point))
                        .or_else(|| pick_any_continuous(&current, map, point))
                }
            }?;
            let partners = index.get(&target.column)?.opposite(target.coeff);
            let mut best_next: Option<(usize, exact::Derivation)> = None;
            let mut tried = 0_usize;
            for partner in partners {
                if tried >= MAX_AGGR_PARTNERS {
                    break;
                }
                if partner.coeff.signum() == target.coeff.signum() {
                    continue;
                }
                let Some(other) = bases.get(partner.index) else {
                    continue;
                };
                *touched = touched.saturating_add(current.len().min(other.len()) as u64);
                let Some(next) =
                    cancel(&current, other, target.column, target.coeff, partner.coeff)
                else {
                    continue;
                };
                if next.is_empty() {
                    continue;
                }
                tried += 1;
                *touched = touched.saturating_add(next.len() as u64);
                let remaining_bad = count_bad(&next, map, boxes, vubs, point);
                let remaining_cont = match scope {
                    PartnerScope::Standard => 0,
                    PartnerScope::UnboundedContinuousElimination => count_continuous(&next, map),
                };
                let score_bad = remaining_bad.saturating_add(remaining_cont);
                let better = match &best_next {
                    None => true,
                    Some((best_bad, best_deriv)) => {
                        (score_bad, next.len()) < (*best_bad, best_deriv.len())
                    }
                };
                if better {
                    best_next = Some((score_bad, next));
                }
            }
            let (score_bad, next) = best_next?;
            let remaining_bad = count_bad(&next, map, boxes, vubs, point);
            let unbounded_left = has_unbounded(&next, map, boxes, vubs, point);
            let cont_left = match scope {
                PartnerScope::Standard => 0,
                PartnerScope::UnboundedContinuousElimination => count_continuous(&next, map),
            };
            let acceptable = match scope {
                PartnerScope::Standard => {
                    !unbounded_left && (initial_unbounded || remaining_bad == 0)
                }
                PartnerScope::UnboundedContinuousElimination => {
                    !unbounded_left && remaining_bad == 0 && cont_left == 0
                }
            };
            if acceptable {
                let replace = match &best_overall {
                    None => true,
                    Some((prev_bad, prev_deriv)) => {
                        (score_bad, next.len()) < (*prev_bad, prev_deriv.len())
                    }
                };
                if replace {
                    best_overall = Some((score_bad, next.clone()));
                }
            }
            current = next;
            if remaining_bad == 0 && !unbounded_left && cont_left == 0 {
                break;
            }
        }

        best_overall.map(|(_, deriv)| deriv)
    }

    fn abs_row_fingerprint(base: &exact::Derivation) -> (usize, u64) {
        let mut hash = 0x9E37_79B9_7F4A_7C15_u64 ^ (base.upper().unsigned_abs() as u64);
        for (col, coeff) in base.terms() {
            let term_mix = ((col.slot() as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                ^ (coeff.unsigned_abs() as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
            hash = hash.rotate_left(13) ^ term_mix;
        }
        (base.len(), hash)
    }

    fn is_negated_pair(left: &exact::Derivation, right: &exact::Derivation) -> bool {
        let Some(neg_upper) = left.upper().checked_neg() else {
            return false;
        };
        if right.upper() != neg_upper || left.len() != right.len() {
            return false;
        }
        left.terms()
            .zip(right.terms())
            .all(|((lc, lv), (rc, rv))| lc == rc && lv.checked_neg().is_some_and(|neg| neg == rv))
    }

    fn detect_equalities(bases: &[exact::Derivation]) -> Vec<RowSense> {
        let mut by_key: BTreeMap<(usize, u64), Vec<usize>> = BTreeMap::new();
        for (idx, base) in bases.iter().enumerate() {
            if base.is_empty() {
                continue;
            }
            by_key
                .entry(abs_row_fingerprint(base))
                .or_default()
                .push(idx);
        }
        let mut equalities = vec![RowSense::Inequality; bases.len()];
        for (idx, base) in bases.iter().enumerate() {
            if base.is_empty() {
                continue;
            }
            let key = abs_row_fingerprint(base);
            if let Some(bucket) = by_key.get(&key)
                && bucket.iter().any(|&other| {
                    bases
                        .get(other)
                        .is_some_and(|rhs| is_negated_pair(base, rhs))
                })
                && let Some(slot) = equalities.get_mut(idx)
            {
                *slot = RowSense::Equality;
            }
        }
        equalities
    }

    fn is_free_continuous(col: column::Id, map: &map::Map, boxes: &boxes::Boxes) -> bool {
        if map.integrality(col) != Some(core_column::Integrality::Continuous) {
            return false;
        }
        let Some((lo, hi)) = boxes.column_sides(col) else {
            return false;
        };
        let steering = boxes.column_steering(col);
        steering.lower
            || steering.upper
            || !matches!(lo, core_column::Side::Finite(_))
            || !matches!(hi, core_column::Side::Finite(_))
    }

    fn count_free_continuous(
        derivation: &exact::Derivation,
        map: &map::Map,
        boxes: &boxes::Boxes,
    ) -> usize {
        derivation
            .terms()
            .filter(|(col, _)| is_free_continuous(*col, map, boxes))
            .count()
    }

    fn count_continuous(derivation: &exact::Derivation, map: &map::Map) -> usize {
        derivation
            .terms()
            .filter(|(col, _)| map.integrality(*col) == Some(core_column::Integrality::Continuous))
            .count()
    }

    fn pick_any_continuous(
        derivation: &exact::Derivation,
        map: &map::Map,
        point: &vertex::Vertex,
    ) -> Option<Target> {
        derivation
            .terms()
            .filter(|(col, _)| map.integrality(*col) == Some(core_column::Integrality::Continuous))
            .map(|(col, coeff)| {
                let penalty = coeff.unsigned_abs() as f64 * point.value(col).abs().max(1.0);
                Target {
                    column: col,
                    coeff,
                    penalty,
                    kind: TargetKind::Bounded,
                }
            })
            .max_by(|left, right| match left.penalty.total_cmp(&right.penalty) {
                Ordering::Equal => right.column.cmp(&left.column),
                other => other,
            })
    }

    fn pick_free_continuous(
        derivation: &exact::Derivation,
        map: &map::Map,
        boxes: &boxes::Boxes,
        point: &vertex::Vertex,
    ) -> Option<Target> {
        derivation
            .terms()
            .filter(|(col, _)| is_free_continuous(*col, map, boxes))
            .map(|(col, coeff)| {
                let penalty = coeff.unsigned_abs() as f64 * point.value(col).abs().max(1.0);
                Target {
                    column: col,
                    coeff,
                    penalty,
                    kind: TargetKind::Unbounded,
                }
            })
            .max_by(|left, right| match left.penalty.total_cmp(&right.penalty) {
                Ordering::Equal => right.column.cmp(&left.column),
                other => other,
            })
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
    ) -> Option<Penalty> {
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
            (false, false) => Some(Penalty {
                score: mag * 1e18,
                kind: TargetKind::Unbounded,
            }),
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
                (shifted_neg && dist > BOUND_DIST_EPS).then_some(Penalty {
                    score: mag * dist,
                    kind: TargetKind::Bounded,
                })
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
                let penalty = target_penalty(col, coeff, boxes, vubs, point)?;
                Some(Target {
                    column: col,
                    coeff,
                    penalty: penalty.score,
                    kind: penalty.kind,
                })
            })
            .max_by(|left, right| {
                left.kind.cmp(&right.kind).then_with(|| {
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
                    .is_some_and(|penalty| penalty.kind == TargetKind::Unbounded)
        })
    }
}

use std::cmp::Ordering;
use std::collections::BTreeSet;

use crate::cut::{self, exact, separation, strong_cg};
use crate::lp::structure::vub;
use crate::lp::{boxes, column, map, vertex};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SelectiveStrongCg {
    On,
    Off,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Cmir<'a> {
    map: &'a map::Map,
    boxes: &'a boxes::Boxes,
    vubs: &'a vub::Vubs,
    point: &'a vertex::Vertex,
}

impl<'a> Cmir<'a> {
    const DIVISORS: usize = 12;
    const FRAC_SEEDS: usize = 4;
    const MIN_FRAC_SEED_MAG: i128 = 100;
    const COMPLEMENTS: usize = 8;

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

    pub(crate) fn separate_budgeted(
        &self,
        bases: &[exact::Derivation],
        strong_cg_mode: SelectiveStrongCg,
        entry_budget: u64,
    ) -> separation::Separated {
        if entry_budget == 0 {
            return separation::Separated::new(Vec::new(), 0);
        }
        let aggr_budget = (entry_budget / 3).max(1_024);
        let (aggregated, aggr_touched) = aggregate::collect(
            bases,
            self.map,
            self.boxes,
            self.vubs,
            self.point,
            aggr_budget,
        );
        let mut touched = aggr_touched;

        let mut ranked: Vec<(f64, usize, &exact::Derivation, aggregate::EliminationKind)> = bases
            .iter()
            .map(|base| (base, aggregate::EliminationKind::Standard))
            .chain(aggregated.iter().map(|(base, elim)| (base, *elim)))
            .enumerate()
            .map(|(idx, (base, elim))| {
                let activity: f64 = base
                    .terms()
                    .map(|(id, coeff)| coeff as f64 * self.point.value(id))
                    .sum();
                let slack = (base.upper() as f64 - activity).max(0.0);
                (slack, idx, base, elim)
            })
            .collect();
        ranked.sort_by(|left, right| {
            left.0
                .total_cmp(&right.0)
                .then_with(|| left.2.len().cmp(&right.2.len()))
                .then_with(|| left.1.cmp(&right.1))
        });

        let mir_budget = match strong_cg_mode {
            SelectiveStrongCg::On => entry_budget.saturating_sub(entry_budget / 4),
            SelectiveStrongCg::Off => entry_budget,
        };
        let mut seen: BTreeSet<(Vec<(column::Id, i64)>, i64)> = BTreeSet::new();
        let mut cuts: Vec<cut::Cut> = Vec::new();
        for (processed, (_, _, base, elim)) in ranked.into_iter().enumerate() {
            if processed > 0 && touched >= mir_budget {
                break;
            }
            let row_len = base.len() as u64;
            let Some(transformed) =
                transformed::Transformed::new(base, self.map, self.boxes, self.vubs, self.point)
            else {
                touched = touched.saturating_add(row_len);
                continue;
            };
            if let Some(cut) = self.best(&transformed, elim) {
                touched = touched.saturating_add(row_len.saturating_mul(48));
                if seen.insert((cut.terms().to_vec(), cut.upper())) {
                    cuts.push(cut);
                }
            } else {
                touched = touched.saturating_add(row_len);
            }
        }

        if strong_cg_mode == SelectiveStrongCg::On {
            let remaining = entry_budget.saturating_sub(touched).max(entry_budget / 4);
            let strong = strong_cg::StrongCg::new(self.map, self.boxes, self.vubs, self.point)
                .separate_budgeted(bases, remaining);
            touched = touched.saturating_add(strong.touched());
            for cut in strong.into_cuts() {
                if seen.insert((cut.terms().to_vec(), cut.upper())) {
                    cuts.push(cut);
                }
            }
        }

        separation::Separated::new(cuts, touched)
    }

    fn best(
        &self,
        transformed: &transformed::Transformed,
        elim: aggregate::EliminationKind,
    ) -> Option<cut::Cut> {
        let mut raw_divs: Vec<i128> = transformed
            .integers()
            .iter()
            .filter(|integer| integer.interior())
            .filter_map(Integer::magnitude)
            .collect();
        let max_mag = raw_divs.iter().copied().max().unwrap_or(0);
        raw_divs.sort_unstable_by(|left, right| right.cmp(left));
        raw_divs.dedup();
        raw_divs.truncate(Cmir::DIVISORS);

        let mut divisors = raw_divs.clone();
        for (i, &left) in raw_divs.iter().enumerate() {
            for &right in raw_divs.iter().skip(i + 1) {
                let Ok(g) = i128::try_from(milp_exact::integer::gcd_i128(left, right)) else {
                    continue;
                };
                if g > 1 {
                    divisors.push(g);
                    if left / g > 1 {
                        divisors.push(left / g);
                    }
                    if right / g > 1 {
                        divisors.push(right / g);
                    }
                }
            }
        }
        divisors.sort_unstable_by(|left, right| right.cmp(left));
        divisors.dedup();

        let seeded = match elim {
            aggregate::EliminationKind::AllContinuousEliminated
                if max_mag >= Cmir::MIN_FRAC_SEED_MAG =>
            {
                let mut frac_mags: Vec<i128> = transformed
                    .integers()
                    .iter()
                    .filter(|integer| integer.interior())
                    .filter_map(|integer| {
                        let val = self.point.value(integer.column());
                        let frac = val - val.floor();
                        (frac.is_finite() && (0.05..=0.95).contains(&frac))
                            .then(|| integer.magnitude())
                            .flatten()
                    })
                    .collect();
                frac_mags.sort_unstable_by(|left, right| right.cmp(left));
                frac_mags.dedup();
                frac_mags.truncate(Cmir::FRAC_SEEDS);
                for div in divisors {
                    if frac_mags.len() >= Cmir::DIVISORS {
                        break;
                    }
                    if !frac_mags.contains(&div) {
                        frac_mags.push(div);
                    }
                }
                frac_mags
            }
            aggregate::EliminationKind::Standard
            | aggregate::EliminationKind::AllContinuousEliminated => {
                divisors.truncate(Cmir::DIVISORS);
                divisors
            }
        };

        let (divisor, scale, cut) = seeded
            .into_iter()
            .take(Cmir::DIVISORS)
            .flat_map(|divisor| [1, 2, 3, 4, 8].map(|scale| (divisor, scale)))
            .filter_map(|(divisor, scale)| {
                Some((divisor, scale, self.cut(transformed, divisor, scale)?))
            })
            .max_by(|left, right| self.compare(&left.2, &right.2))?;

        let mut candidates: Vec<_> = transformed
            .integers()
            .iter()
            .filter(|integer| integer.complementable() && integer.interior())
            .collect();
        candidates.sort_by(|left, right| {
            let share = |integer: &&Integer| {
                integer
                    .range()
                    .map_or(0.0, |range| integer.distance() / range)
            };
            share(right).total_cmp(&share(left))
        });

        let (_, cut) = candidates.into_iter().take(Cmir::COMPLEMENTS).fold(
            (transformed.clone(), cut),
            |(row, best), integer| {
                let Some(flipped) = row.complemented(integer.column()) else {
                    return (row, best);
                };
                match self.cut(&flipped, divisor, scale) {
                    Some(cut) if self.compare(&cut, &best) == Ordering::Greater => (flipped, cut),
                    _ => (row, best),
                }
            },
        );

        (cut.efficacy(self.point) > 0.0).then_some(cut)
    }

    fn cut(
        &self,
        transformed: &transformed::Transformed,
        divisor: i128,
        scale: i128,
    ) -> Option<cut::Cut> {
        let mir_cut = transformed.rounded(divisor, scale).and_then(|derived| {
            derived
                .cut(cut::Family::Mir, self.map, self.boxes)
                .or_else(|| {
                    derived.relaxed_cut(
                        cut::Family::Mir,
                        self.map,
                        self.boxes,
                        self.point,
                        1_i128 << 24,
                    )
                })
        });
        let cg_cut = if transformed.slacks().is_empty() {
            divisor
                .checked_mul(scale)
                .and_then(|eff_div| strong_cg::strengthen_transformed(transformed, eff_div))
                .and_then(|derived| derived.cut(cut::Family::Mir, self.map, self.boxes))
                .filter(|cut| {
                    let efficacy = cut.efficacy(self.point);
                    efficacy.is_finite() && efficacy > 0.0
                })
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

    fn compare(&self, left: &cut::Cut, right: &cut::Cut) -> Ordering {
        left.efficacy(self.point)
            .total_cmp(&right.efficacy(self.point))
    }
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

    use proptest::prelude::*;

    use milp_simplex::{bound, row};

    use crate::cut::base;
    use crate::cut::exact;
    use crate::cut::fixture;
    use crate::lp::structure::{inequality, vub};
    use crate::lp::vertex;
    use crate::model::row as core_row;
    use crate::model::{column, level};
    use crate::testing::mixed as drawn;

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
        let free_ub = base.freed(vec![(2, bound::Side::Upper)]);
        let enumeration = fixture::Enumeration::new(&free_ub);
        assert!(enumeration.feasible());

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

    #[test]
    fn unbounded_continuous_equality_chain_eliminates_all_continuous_and_seeds_divisors() {
        // Two [0,1] binary groups linked via free-upper continuous variables:
        //   300 x0 + 200 x1 - u1 = 0
        //   200 x2 + 200 x3 - u2 = 0
        //   4 u1 - 5 u2 <= 0   (u1, u2 >= 0, upper Side::Free)
        // Eliminating u1 and u2 yields 1200 x0 + 800 x1 - 1000 x2 - 1000 x3 <= 0,
        // which cuts off (0.5, 1.0, 0.0, 1.0, 350.0, 200.0) without violating any [0,1] point.
        let mixed = fixture::Mixed::new(
            vec![
                (0, 1, INTEGER),
                (0, 1, INTEGER),
                (0, 1, INTEGER),
                (0, 1, INTEGER),
                (0, 1_000, CONTINUOUS),
                (0, 1_000, CONTINUOUS),
            ],
            vec![
                (vec![300, 200, 0, 0, -1, 0], row::Range::Equal(0)),
                (vec![0, 0, 200, 200, 0, -1], row::Range::Equal(0)),
                (vec![0, 0, 0, 0, 4, -5], row::Range::AtMost(0)),
            ],
        )
        .freed(vec![(4, bound::Side::Upper), (5, bound::Side::Upper)]);
        let enumeration = fixture::Enumeration::new(&mixed);
        assert!(enumeration.feasible());

        let proposed = fixture::Proposed::new(BTreeMap::from([(
            base::BasePurpose::Aggregation,
            vec![
                base::BaseRecipe::row(core_row::Id::new(0), 1),
                base::BaseRecipe::row(core_row::Id::new(1), 1),
                base::BaseRecipe::row(core_row::Id::new(2), 1),
                base::BaseRecipe::row(core_row::Id::new(0), -1),
                base::BaseRecipe::row(core_row::Id::new(1), -1),
            ],
        )]));
        let point = vertex::Vertex::new(vec![0.5, 1.0, 0.0, 1.0, 350.0, 200.0]);
        let cuts = proposed.cuts(&mixed, &point);
        assert!(!cuts.is_empty(), "expected eliminated MIR cut on chain");
        for cut in &cuts {
            assert!(enumeration.cut(cut).is_ok());
        }
        assert!(cuts.iter().any(|cut| cut.efficacy(&point) > 1e-6));
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(128))]

        #[test]
        fn proptest_unbounded_continuous_equality_chains_never_cut_feasible_points(
            w1 in 100_i64..400,
            w2 in 100_i64..400,
            w3 in 100_i64..400,
            w4 in 100_i64..400,
            alpha in 1_i64..6,
            beta in 1_i64..6,
            frac_choice in 0_u8..4,
        ) {
            let mixed = fixture::Mixed::new(
                vec![
                    (0, 1, INTEGER),
                    (0, 1, INTEGER),
                    (0, 1, INTEGER),
                    (0, 1, INTEGER),
                    (0, 2_000, CONTINUOUS),
                    (0, 2_000, CONTINUOUS),
                ],
                vec![
                    (vec![w1, w2, 0, 0, -1, 0], row::Range::Equal(0)),
                    (vec![0, 0, w3, w4, 0, -1], row::Range::Equal(0)),
                    (vec![0, 0, 0, 0, alpha, -beta], row::Range::AtMost(0)),
                ],
            )
            .freed(vec![
                (4, bound::Side::Upper),
                (5, bound::Side::Upper),
            ]);
            let enumeration = fixture::Enumeration::new(&mixed);
            if !enumeration.feasible() {
                return Ok(());
            }
            let x0 = f64::from(frac_choice + 1) / 5.0;
            let x1 = 0.5;
            let x2 = 0.25;
            let x3 = 0.75;
            let u1 = (w1 as f64) * x0 + (w2 as f64) * x1;
            let u2 = (w3 as f64) * x2 + (w4 as f64) * x3;
            let point = vertex::Vertex::new(vec![x0, x1, x2, x3, u1, u2]);
            let proposed = fixture::Proposed::new(BTreeMap::from([(
                base::BasePurpose::Aggregation,
                vec![
                    base::BaseRecipe::row(core_row::Id::new(0), 1),
                    base::BaseRecipe::row(core_row::Id::new(0), -1),
                    base::BaseRecipe::row(core_row::Id::new(1), 1),
                    base::BaseRecipe::row(core_row::Id::new(1), -1),
                    base::BaseRecipe::row(core_row::Id::new(2), 1),
                ],
            )]));
            for cut in proposed.cuts(&mixed, &point) {
                prop_assert!(
                    enumeration.cut(&cut).is_ok(),
                    "invalid chain MIR cut {:?}",
                    cut
                );
            }
        }

        #[test]
        fn proptest_cmir_aggregation_and_strengthening_are_valid(
            seed in 0_u64..10_000,
            free_cont in any::<bool>(),
            frac_choice in 0_u8..4,
        ) {
            let drawn = drawn::Mixed::draw(seed);
            if drawn.rows.is_empty() || drawn.continuous.len() > 2 {
                return Ok(());
            }
            let columns: Vec<(i64, i64, column::Integrality)> = drawn
                .integers
                .iter()
                .map(|(lo, hi)| (*lo, *hi, INTEGER))
                .chain(
                    drawn
                        .continuous
                        .iter()
                        .map(|(lo, hi)| (*lo, *hi, CONTINUOUS)),
                )
                .collect();
            let mut mixed = fixture::Mixed::new(columns, drawn.rows.clone());
            if free_cont && !drawn.continuous.is_empty() {
                mixed = mixed.freed(vec![(drawn.integers.len(), bound::Side::Upper)]);
            }
            let enumeration = fixture::Enumeration::new(&mixed);
            if !enumeration.feasible() {
                return Ok(());
            }
            let point: Vec<f64> = mixed
                .columns()
                .iter()
                .map(|(lo, hi, _)| {
                    (*lo as f64) + ((hi - lo) as f64) * f64::from(frac_choice) / 4.0
                })
                .collect();
            let mut aggr = Vec::new();
            let mut vub_order = Vec::new();
            for row_idx in 0..mixed.rows().len() {
                if let Ok(id) = u32::try_from(row_idx) {
                    aggr.push(base::BaseRecipe::row(core_row::Id::new(id), 1));
                    aggr.push(base::BaseRecipe::row(core_row::Id::new(id), -1));
                    vub_order.push(base::BaseRecipe::row(core_row::Id::new(id), 1));
                }
            }
            let proposed = fixture::Proposed::new(BTreeMap::from([
                (base::BasePurpose::Aggregation, aggr),
                (base::BasePurpose::VubOrder, vub_order),
            ]));
            for cut in proposed.cuts(&mixed, &vertex::Vertex::new(point)) {
                prop_assert!(
                    enumeration.cut(&cut).is_ok(),
                    "invalid MIR cut {:?} for seed {}",
                    cut,
                    seed
                );
            }
        }
    }
}
