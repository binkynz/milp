//! {0,1/2}-Chvátal-Gomory cuts.
//!
//! # References
//!
//! - Alberto Caprara, Matteo Fischetti (1996). {0,½}-Chvátal-Gomory cuts. Mathematical Programming 74(3):221-235.
//! - Arie M. C. A. Koster, Adrian Zymolka, Manuel Kutschka (2009). Algorithms to separate {0,½}-Chvátal-Gomory cuts. Algorithmica 55(2):375-391.

use std::collections::BTreeMap;

use crate::control::{job, tally};
use crate::cut;
use crate::cut::{elimination, exact, mir, parity, separation};
use crate::lp::{boxes, column, map, vertex};
use crate::model::column as core_column;

#[derive(Clone, Copy, Debug)]
pub(crate) struct ZeroHalf<'a> {
    map: &'a map::Map,
    boxes: &'a boxes::Boxes,
    point: &'a vertex::Vertex,
}

impl<'a> ZeroHalf<'a> {
    const ROWS: usize = 500;
    const COLUMNS: usize = 500;
    const FOUND: usize = 64;

    pub(crate) fn new(
        map: &'a map::Map,
        boxes: &'a boxes::Boxes,
        point: &'a vertex::Vertex,
    ) -> ZeroHalf<'a> {
        ZeroHalf { map, boxes, point }
    }

    pub(crate) fn separate(
        &self,
        candidates: &[exact::Derivation],
        pace: &mut job::Pace,
    ) -> separation::Separated {
        let integer: Vec<&exact::Derivation> = candidates
            .iter()
            .filter(|base| {
                base.terms().all(|(id, _)| {
                    self.map.integrality(id) == Some(core_column::Integrality::Integer)
                })
            })
            .collect();
        let bases = self.bases(&integer);
        let shifts: BTreeMap<column::Id, (mir::Shift, f64)> = bases
            .iter()
            .flat_map(|(base, _)| base.terms())
            .filter_map(|(id, _)| {
                let range = self.boxes.finite_column(id)?;
                let value = self.point.value(id);
                let shift = mir::Shift::nearer(range.lower(), range.upper(), value);
                Some((id, (shift, shift.distance(value).max(0.0))))
            })
            .collect();
        let odd: Vec<column::Id> = shifts
            .iter()
            .filter(|(_, (_, distance))| *distance > 1e-6)
            .map(|(id, _)| *id)
            .take(ZeroHalf::COLUMNS)
            .collect();
        let slots: BTreeMap<column::Id, parity::Slot> = odd
            .iter()
            .enumerate()
            .map(|(at, id)| (*id, parity::Slot::new(at)))
            .collect();
        let distances = odd
            .iter()
            .map(|id| shifts.get(id).map_or(1.0, |(_, distance)| *distance))
            .collect();

        let shape = parity::Shape::new(bases.len(), odd.len());
        let system: Vec<parity::Parity> = bases
            .iter()
            .enumerate()
            .filter_map(|(at, (row, _))| {
                let columns: Vec<parity::Slot> = row
                    .terms()
                    .filter(|(_, value)| value.rem_euclid(2) == 1)
                    .filter_map(|(id, _)| slots.get(&id).copied())
                    .collect();
                let right = row.terms().try_fold(row.upper(), |right, (id, value)| {
                    let (_, constant) = shifts.get(&id)?.0.apply(value)?;
                    right.checked_sub(constant)
                })?;
                Some(parity::Parity::new(
                    parity::Base::new(at),
                    &columns,
                    parity::Remainder::of(right),
                    shape,
                ))
            })
            .collect();
        let rows = system.len();
        let slacks = bases.iter().map(|(_, slack)| *slack).collect();
        let (found, touched) =
            elimination::Elimination::new(system, slacks, distances).sets(ZeroHalf::FOUND, pace);
        let mut going = found.is_some() && pace.did() == job::Verdict::Go;
        let found = found.unwrap_or_default();

        let (evened, built): (Vec<Option<exact::Derivation>>, Vec<u64>) = found
            .iter()
            .map_while(|rows| {
                going.then(|| {
                    let (evened, built, verdict) = self.evened(&bases, &shifts, rows, pace);
                    going = verdict == job::Verdict::Go;
                    (evened.filter(|_| going), built)
                })
            })
            .unzip();
        let built = built.into_iter().fold(0, u64::saturating_add);
        let evened: Vec<exact::Derivation> = evened.into_iter().flatten().collect();
        let odd_right: Vec<&exact::Derivation> = evened
            .iter()
            .filter(|evened| evened.upper().rem_euclid(2) == 1)
            .collect();
        let cuts: Vec<cut::Cut> = odd_right
            .iter()
            .filter_map(|evened| self.halved(evened))
            .collect();
        tracing::debug!(
            family = cut::Family::ZeroHalf.name(),
            touched,
            proposed = candidates.len(),
            integer = integer.len(),
            slack = bases.len(),
            odd = odd.len(),
            system = rows,
            sets = found.len(),
            evened = evened.len(),
            odd_right = odd_right.len(),
            refused = odd_right.len().saturating_sub(cuts.len()),
            derived = cuts.len(),
            "separated"
        );

        separation::Separated::apart(cuts, touched, tally::Apart::derivation(built))
    }

    fn bases(&self, candidates: &[&exact::Derivation]) -> Vec<(exact::Derivation, f64)> {
        let mut bases: Vec<(exact::Derivation, f64)> = candidates
            .iter()
            .map(|base| {
                let activity: f64 = base
                    .terms()
                    .map(|(id, value)| value as f64 * self.point.value(id))
                    .sum();
                let slack = (base.upper() as f64 - activity).max(0.0);
                (*base, slack)
            })
            .filter(|(_, slack)| *slack < 1.0 - 1e-6)
            .map(|(base, slack)| (base.clone(), slack))
            .collect();
        bases.sort_by(|left, right| left.1.total_cmp(&right.1));
        bases.truncate(ZeroHalf::ROWS);

        bases
    }

    fn evened(
        &self,
        bases: &[(exact::Derivation, f64)],
        shifts: &BTreeMap<column::Id, (mir::Shift, f64)>,
        rows: &[parity::Base],
        pace: &mut job::Pace,
    ) -> (Option<exact::Derivation>, u64, job::Verdict) {
        let mut built: u64 = 0;
        let mut ended = job::Verdict::Go;
        let mut sum = match exact::Derivation::new([], 0) {
            Some(empty) => empty,
            None => return (None, built, ended),
        };
        for row in rows {
            if ended != job::Verdict::Go {
                return (None, built, ended);
            }
            let Some((base, _)) = bases.get(row.get()) else {
                return (None, built, ended);
            };
            let terms = (sum.len() as u64).saturating_add(base.len() as u64);
            built = built.saturating_add(terms);
            ended = pace.step(tally::Tally::apart(tally::Apart::derivation(terms)), terms);
            let Some(next) = sum.plus(base, 1) else {
                return (None, built, ended);
            };
            sum = next;
        }
        if ended != job::Verdict::Go {
            return (None, built, ended);
        }

        // Shift every odd-coefficient column by one bound derivation in a single O(N) pass so
        // wide rows do not rebuild the full term map per odd column.
        let step_terms = (sum.len() as u64).max(1);
        built = built.saturating_add(step_terms);
        ended = pace.step(
            tally::Tally::apart(tally::Apart::derivation(step_terms)),
            step_terms,
        );
        if ended != job::Verdict::Go {
            return (None, built, ended);
        }
        let mut upper = sum.upper();
        let mut terms: Vec<(column::Id, i128)> = Vec::with_capacity(sum.len());
        for (id, value) in sum.terms() {
            if value.rem_euclid(2) == 0 {
                terms.push((id, value));
                continue;
            }
            let Some((shift, _)) = shifts.get(&id) else {
                return (None, built, ended);
            };
            let adjusted = match shift {
                mir::Shift::Lower(lower) => {
                    let Some(next_upper) = upper.checked_sub(i128::from(*lower)) else {
                        return (None, built, ended);
                    };
                    upper = next_upper;
                    value.checked_sub(1)
                }
                mir::Shift::Upper(upper_bound) => {
                    let Some(next_upper) = upper.checked_add(i128::from(*upper_bound)) else {
                        return (None, built, ended);
                    };
                    upper = next_upper;
                    value.checked_add(1)
                }
            };
            let Some(adjusted) = adjusted else {
                return (None, built, ended);
            };
            if adjusted != 0 {
                terms.push((id, adjusted));
            }
        }
        let evened = exact::Derivation::new(terms, upper);

        (evened, built, ended)
    }

    fn halved(&self, evened: &exact::Derivation) -> Option<cut::Cut> {
        exact::Derivation::new(
            evened.terms().map(|(id, value)| (id, value / 2)),
            evened.upper().div_euclid(2),
        )?
        .cut(cut::Family::ZeroHalf, self.map, self.boxes)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use milp_simplex::row;

    use crate::cut;
    use crate::cut::{base, fixture};
    use crate::lp::vertex;
    use crate::model::column;
    use crate::model::row as core_row;

    fn separated(integrality: column::Integrality) -> (fixture::Mixed, Vec<cut::Cut>) {
        let mixed = fixture::Mixed::new(
            vec![(0, 1, integrality)],
            vec![(vec![2], row::Range::AtMost(1))],
        );
        let proposed = fixture::Proposed::new(BTreeMap::from([(
            base::BasePurpose::ZeroHalf,
            vec![base::BaseRecipe::row(core_row::Id::new(0), 1)],
        )]));
        let cuts = proposed.cuts(&mixed, &vertex::Vertex::new(vec![0.5]));

        (mixed, cuts)
    }

    #[test]
    fn a_candidate_with_a_continuous_column_gives_no_zero_half_cut() {
        let (mixed, cuts) = separated(column::Integrality::Continuous);
        let enumeration = fixture::Enumeration::new(&mixed);
        for cut in &cuts {
            enumeration.cut(cut).unwrap();
        }
        assert!(cuts.is_empty(), "{cuts:?}");

        let (mixed, cuts) = separated(column::Integrality::Integer);
        let enumeration = fixture::Enumeration::new(&mixed);
        for cut in &cuts {
            enumeration.cut(cut).unwrap();
        }
        assert!(
            cuts.iter()
                .any(|cut| cut.family() == cut::Family::ZeroHalf && cut.upper() == 0),
            "{cuts:?}"
        );
    }

    #[test]
    fn a_zero_half_pass_counts_the_terms_its_sums_built_apart() {
        let mixed = fixture::Mixed::new(
            vec![(0, 1, column::Integrality::Integer)],
            vec![(vec![2], row::Range::AtMost(1))],
        );
        let proposed = fixture::Proposed::new(BTreeMap::from([(
            base::BasePurpose::ZeroHalf,
            vec![base::BaseRecipe::row(core_row::Id::new(0), 1)],
        )]));
        let point = vertex::Vertex::new(vec![0.5]);

        let passes = proposed.separated(&mixed, &point);
        let derived: u64 = passes
            .iter()
            .map(|pass| pass.counted_apart().derived())
            .sum();

        assert!(derived > 0, "{passes:?}");
        assert_eq!(
            passes
                .into_iter()
                .flat_map(|pass| pass.into_cuts())
                .collect::<Vec<_>>(),
            proposed.cuts(&mixed, &point)
        );
    }

    #[test]
    fn wide_odd_zero_half_derivation_shifts_in_one_linear_pass() {
        let count = 2_000_usize;
        let columns = vec![(0, 1, column::Integrality::Integer); count];
        let coeffs: Vec<i64> = std::iter::once(3)
            .chain(std::iter::repeat_n(1, count - 1))
            .collect();
        let mixed = fixture::Mixed::new(columns, vec![(coeffs, row::Range::AtMost(1))]);
        let proposed = fixture::Proposed::new(BTreeMap::from([(
            base::BasePurpose::ZeroHalf,
            vec![base::BaseRecipe::row(core_row::Id::new(0), 1)],
        )]));
        let point: Vec<f64> = std::iter::once(0.5)
            .chain(std::iter::repeat_n(0.0, count - 1))
            .collect();
        let point = vertex::Vertex::new(point);
        let cuts = proposed.cuts(&mixed, &point);

        assert!(
            cuts.iter()
                .any(|cut| cut.family() == cut::Family::ZeroHalf && cut.upper() == 0),
            "{cuts:?}"
        );
    }
}
