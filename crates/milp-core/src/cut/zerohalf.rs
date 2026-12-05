//! {0,1/2}-Chvátal-Gomory cuts.
//!
//! # References
//!
//! - Alberto Caprara, Matteo Fischetti (1996). {0,½}-Chvátal-Gomory cuts. Mathematical Programming 74(3):221-235.
//! - Arie M. C. A. Koster, Adrian Zymolka, Manuel Kutschka (2009). Algorithms to separate {0,½}-Chvátal-Gomory cuts. Algorithmica 55(2):375-391.

use std::collections::{BTreeMap, BTreeSet};

use crate::control::{job, tally};
use crate::cut;
use crate::cut::{base, elimination, exact, mir, parity, separation};
use crate::lp::{boxes, column, map, vertex};
use crate::model::column as core_column;

#[derive(Clone, Copy, Debug)]
pub(crate) struct ZeroHalf<'a> {
    map: &'a map::Map,
    boxes: &'a boxes::Boxes,
    point: &'a vertex::Vertex,
}

impl<'a> ZeroHalf<'a> {
    const FOUND: usize = 64;
    const MIN_EFFICACY: f64 = 1e-4;
    const MIN_ELIM_BUDGET: u64 = 4_096;

    pub(crate) fn new(
        map: &'a map::Map,
        boxes: &'a boxes::Boxes,
        point: &'a vertex::Vertex,
    ) -> ZeroHalf<'a> {
        ZeroHalf { map, boxes, point }
    }

    #[cfg(test)]
    pub(crate) fn separate(
        &self,
        candidates: &[exact::Derivation],
        pace: &mut job::Pace,
    ) -> separation::Separated {
        self.separate_budgeted(candidates, pace, u64::MAX)
    }

    pub(crate) fn separate_budgeted(
        &self,
        candidates: &[exact::Derivation],
        pace: &mut job::Pace,
        entry_budget: u64,
    ) -> separation::Separated {
        if entry_budget == 0 {
            return separation::Separated::new(Vec::new(), 0);
        }
        let integer: Vec<&exact::Derivation> = candidates
            .iter()
            .filter(|base| {
                base.terms().all(|(id, _)| {
                    self.map.integrality(id) == Some(core_column::Integrality::Integer)
                })
            })
            .collect();
        let scan_touched: u64 = integer
            .iter()
            .map(|base| base.len() as u64)
            .fold(0, u64::saturating_add);
        let shifts = self.collect_shifts(&integer);
        let ranked = self.ranked_bases(&integer, &shifts);

        let valid_bases: Vec<(&exact::Derivation, f64)> = ranked
            .into_iter()
            .filter(|(row, _)| {
                row.terms()
                    .all(|(id, value)| value.rem_euclid(2) == 0 || shifts.contains_key(&id))
            })
            .collect();
        let mut odd_set: BTreeMap<column::Id, usize> = BTreeMap::new();
        for &(row, _) in &valid_bases {
            for (id, value) in row.terms() {
                if value.rem_euclid(2) == 1 {
                    *odd_set.entry(id).or_insert(0) += 1;
                }
            }
        }

        let elim_budget = match entry_budget {
            u64::MAX => u64::MAX,
            budget => (budget / 2).max(ZeroHalf::MIN_ELIM_BUDGET),
        };
        let mut selected_bases: Vec<(exact::Derivation, f64)> = Vec::new();
        let mut active_odd: BTreeSet<column::Id> = BTreeSet::new();
        for (row, slack) in valid_bases {
            let mut new_cols = 0_usize;
            for (id, value) in row.terms() {
                if value.rem_euclid(2) == 1
                    && !active_odd.contains(&id)
                    && odd_set.get(&id).copied().unwrap_or(0) >= 2
                    && shifts
                        .get(&id)
                        .is_some_and(|(_, distance)| *distance > 1e-6)
                {
                    new_cols = new_cols.saturating_add(1);
                }
            }
            let next_rows = selected_bases.len().saturating_add(1) as u64;
            let next_cols = active_odd.len().saturating_add(new_cols) as u64;
            let elim_cost = |rows_n: u64, cols_n: u64| {
                rows_n
                    .saturating_mul(cols_n)
                    .saturating_mul(1_u64.saturating_add(rows_n / 32))
            };
            if !selected_bases.is_empty() && elim_cost(next_rows, next_cols) > elim_budget {
                if elim_cost(next_rows, active_odd.len() as u64) > elim_budget {
                    break;
                }
                continue;
            }
            for (id, value) in row.terms() {
                if value.rem_euclid(2) == 1
                    && odd_set.get(&id).copied().unwrap_or(0) >= 2
                    && shifts
                        .get(&id)
                        .is_some_and(|(_, distance)| *distance > 1e-6)
                {
                    active_odd.insert(id);
                }
            }
            selected_bases.push((row.clone(), slack));
        }

        let odd: Vec<column::Id> = active_odd.into_iter().collect();
        let slots: BTreeMap<column::Id, parity::Slot> = odd
            .iter()
            .enumerate()
            .map(|(at, id)| (*id, parity::Slot::new(at)))
            .collect();
        let distances: Vec<f64> = odd
            .iter()
            .map(|id| shifts.get(id).map_or(1.0, |(_, distance)| *distance))
            .collect();

        let mut system_bases: Vec<(exact::Derivation, f64)> =
            Vec::with_capacity(selected_bases.len());
        let mut uneliminated: Vec<f64> = Vec::with_capacity(selected_bases.len());
        for (row, slack) in selected_bases {
            let mut excluded_all = 0.0_f64;
            let mut excluded_deg1 = 0.0_f64;
            for (id, value) in row.terms() {
                if value.rem_euclid(2) == 1 && !slots.contains_key(&id) {
                    let dist = shifts.get(&id).map_or(0.0, |(_, d)| *d);
                    if dist > 1e-6 {
                        excluded_all += dist;
                        if odd_set.get(&id).copied().unwrap_or(0) == 1 {
                            excluded_deg1 += dist;
                        }
                    }
                }
            }
            if slack + excluded_all >= 1.0 - 1e-6 {
                continue;
            }
            system_bases.push((row, slack));
            uneliminated.push(excluded_deg1);
        }

        let shape = parity::Shape::new(system_bases.len(), odd.len());
        let system: Vec<parity::Parity> = system_bases
            .iter()
            .enumerate()
            .filter_map(|(at, (row, _))| {
                let columns: Vec<parity::Slot> = row
                    .terms()
                    .filter(|(_, value)| value.rem_euclid(2) == 1)
                    .filter_map(|(id, _)| slots.get(&id).copied())
                    .collect();
                let right = row.terms().try_fold(row.upper(), |right, (id, value)| {
                    if value.rem_euclid(2) == 0 {
                        return Some(right);
                    }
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
        let slacks = system_bases.iter().map(|(_, slack)| *slack).collect();
        let (found, touched) =
            elimination::Elimination::with_uneliminated(system, slacks, distances, uneliminated)
                .sets(ZeroHalf::FOUND, pace);
        let mut going = found.is_some() && pace.did() == job::Verdict::Go;
        let found = found.unwrap_or_default();

        let (evened, built): (Vec<Option<exact::Derivation>>, Vec<u64>) = found
            .iter()
            .map_while(|rows| {
                going.then(|| {
                    let (evened, built, verdict) = self.evened(&system_bases, &shifts, rows, pace);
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
        let total_touched = touched.saturating_add(scan_touched);
        tracing::debug!(
            family = cut::Family::ZeroHalf.name(),
            touched = total_touched,
            proposed = candidates.len(),
            integer = integer.len(),
            slack = system_bases.len(),
            odd = odd.len(),
            system = rows,
            sets = found.len(),
            evened = evened.len(),
            odd_right = odd_right.len(),
            refused = odd_right.len().saturating_sub(cuts.len()),
            derived = cuts.len(),
            "separated"
        );

        separation::Separated::apart(cuts, total_touched, tally::Apart::derivation(built))
    }

    fn collect_shifts(
        &self,
        candidates: &[&exact::Derivation],
    ) -> BTreeMap<column::Id, (mir::Shift, f64)> {
        candidates
            .iter()
            .flat_map(|base| base.terms())
            .filter_map(|(id, _)| {
                let (lower_side, upper_side) = self.boxes.column_sides(id)?;
                let steering = self.boxes.column_steering(id);
                let lower = match (!steering.lower, lower_side) {
                    (true, core_column::Side::Finite(lo)) => Some(lo),
                    _ => None,
                };
                let upper = match (!steering.upper, upper_side) {
                    (true, core_column::Side::Finite(hi)) => Some(hi),
                    _ => None,
                };
                let value = self.point.value(id);
                let shift = match (lower, upper) {
                    (Some(lo), Some(hi)) => mir::Shift::nearer(lo, hi, value),
                    (Some(lo), None) => mir::Shift::Lower(lo),
                    (None, Some(hi)) => mir::Shift::Upper(hi),
                    (None, None) => return None,
                };
                Some((id, (shift, shift.distance(value).max(0.0))))
            })
            .collect()
    }

    fn ranked_bases<'b>(
        &self,
        candidates: &[&'b exact::Derivation],
        shifts: &BTreeMap<column::Id, (mir::Shift, f64)>,
    ) -> Vec<(&'b exact::Derivation, f64)> {
        let mut bases: Vec<(
            base::ZeroHalfAdmission,
            u8,
            f64,
            usize,
            usize,
            &'b exact::Derivation,
            f64,
        )> = candidates
            .iter()
            .enumerate()
            .filter_map(|(idx, base)| {
                let activity: f64 = base
                    .terms()
                    .map(|(id, value)| value as f64 * self.point.value(id))
                    .sum();
                let slack = (base.upper() as f64 - activity).max(0.0);
                if !slack.is_finite() || slack >= 1.0 - 1e-6 {
                    return None;
                }
                let slack_tier = if slack <= 1e-4 {
                    0_u8
                } else if slack <= 0.1 {
                    1_u8
                } else if slack <= 0.5 {
                    2_u8
                } else {
                    3_u8
                };
                let mut parity_violation = 0.0_f64;
                let mut odd_rhs = base.upper();
                for (id, value) in base.terms() {
                    if value.rem_euclid(2) == 1
                        && let Some((shift, dist)) = shifts.get(&id)
                    {
                        parity_violation += dist.min(0.5);
                        if let Some((_, constant)) = shift.apply(value) {
                            odd_rhs = odd_rhs.saturating_sub(constant);
                        }
                    }
                }
                if odd_rhs.rem_euclid(2) == 1 {
                    parity_violation += (1.0 - slack).max(0.0);
                }
                let admission = self.admission(base);
                Some((
                    admission,
                    slack_tier,
                    parity_violation,
                    base.len(),
                    idx,
                    *base,
                    slack,
                ))
            })
            .collect();
        bases.sort_by(|left, right| {
            left.0
                .cmp(&right.0)
                .then_with(|| left.1.cmp(&right.1))
                .then_with(|| right.2.total_cmp(&left.2))
                .then_with(|| left.3.cmp(&right.3))
                .then_with(|| left.6.total_cmp(&right.6))
                .then_with(|| left.4.cmp(&right.4))
        });

        bases
            .into_iter()
            .map(|(_, _, _, _, _, base, slack)| (base, slack))
            .collect()
    }

    fn admission(&self, base: &exact::Derivation) -> base::ZeroHalfAdmission {
        let bounded = base.terms().all(|(id, _)| {
            let steering = self.boxes.column_steering(id);
            !steering.lower
                && !steering.upper
                && matches!(
                    self.boxes.column_sides(id),
                    Some((core_column::Side::Finite(_), core_column::Side::Finite(_)))
                )
        });
        match bounded {
            true => base::ZeroHalfAdmission::Bounded,
            false => base::ZeroHalfAdmission::OneSidedInequality,
        }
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
        let cut = exact::Derivation::new(
            evened.terms().map(|(id, value)| (id, value / 2)),
            evened.upper().div_euclid(2),
        )?
        .cut(cut::Family::ZeroHalf, self.map, self.boxes)?;
        let efficacy = cut.efficacy(self.point);
        (efficacy.is_finite() && efficacy >= ZeroHalf::MIN_EFFICACY).then_some(cut)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use proptest::prelude::*;

    use milp_simplex::{bound, outcome, row, solve};

    use crate::cut;
    use crate::cut::{base, fixture};
    use crate::lp::vertex;
    use crate::model::column;
    use crate::model::row as core_row;
    use crate::testing::mixed as drawn;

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

    #[test]
    fn wide_system_uneliminated_cost_blocks_false_violation() {
        let count = 516_usize;
        let columns = vec![(0, 1, column::Integrality::Integer); count];
        let mut row0 = vec![2_i64, 2];
        row0.resize(count, 1);
        let row1: Vec<i64> = (0..count).map(|idx| i64::from(idx >= count - 4)).collect();
        let mixed = fixture::Mixed::new(
            columns,
            vec![(row0, row::Range::AtMost(1)), (row1, row::Range::AtMost(1))],
        );
        let proposed = fixture::Proposed::new(BTreeMap::from([(
            base::BasePurpose::ZeroHalf,
            vec![
                base::BaseRecipe::row(core_row::Id::new(0), 1),
                base::BaseRecipe::row(core_row::Id::new(1), 1),
            ],
        )]));

        let blocked_point: Vec<f64> = (0..count)
            .map(|idx| {
                if idx == 0 || idx >= count - 2 {
                    0.5
                } else {
                    0.0
                }
            })
            .collect();
        let blocked = proposed.cuts(&mixed, &vertex::Vertex::new(blocked_point));
        assert!(blocked.is_empty(), "{blocked:?}");

        let clean_point: Vec<f64> = std::iter::once(0.5)
            .chain(std::iter::repeat_n(0.0, count - 1))
            .collect();
        let clean_vertex = vertex::Vertex::new(clean_point);
        let separated = proposed.cuts(&mixed, &clean_vertex);
        assert!(
            separated.iter().any(|cut| {
                cut.family() == cut::Family::ZeroHalf && cut.efficacy(&clean_vertex) > 1e-5
            }),
            "{separated:?}"
        );
    }

    #[test]
    fn general_zero_half_rows_with_free_and_large_bounds_solve_cleanly() {
        let int = column::Integrality::Integer;
        // General integer inequality rows with a free upper bound on one column and large finite
        // bounds on bounded columns: must never emit cuts that break NodeLp::append or Engine::solve.
        let mixed = fixture::Mixed::costed(
            vec![(0, 1, int), (0, 1, int), (0, 1_000_000, int), (0, 10, int)],
            vec![
                (vec![2, 2, 0, 1], row::Range::AtMost(3)),
                (vec![0, 2, 2, -1], row::Range::AtMost(2)),
                (vec![1, 1, 1, 0], row::Range::AtLeast(1)),
            ],
            vec![1, 1, 1, 1],
        )
        .freed(vec![(2, bound::Side::Upper)]);
        let mut lp = mixed.lp();
        let point = match lp
            .engine_mut()
            .solve(solve::Request {
                budget: solve::Budget {
                    pivots: solve::Pivots::new(10_000),
                },
                cutoff: None,
                bound: solve::Bound::Each,
            })
            .unwrap()
        {
            outcome::Outcome::Optimal(view) => {
                vertex::Vertex::new(view.values().map(|(_, value)| value).collect())
            }
            other => panic!("unexpected LP outcome: {other:?}"),
        };

        let proposed = fixture::Proposed::new(BTreeMap::from([(
            base::BasePurpose::ZeroHalf,
            vec![
                base::BaseRecipe::row(core_row::Id::new(0), 1),
                base::BaseRecipe::row(core_row::Id::new(1), 1),
                base::BaseRecipe::row(core_row::Id::new(2), -1),
            ],
        )]));
        let cuts = proposed.cuts(&mixed, &point);
        for cut in &cuts {
            assert_eq!(cut.family(), cut::Family::ZeroHalf);
            let appended = lp
                .append(
                    cut.terms(),
                    cut.upper(),
                    cut.proof().validity().unwrap(),
                    None,
                )
                .unwrap();
            assert_ne!(appended, crate::lp::Appended::Refused);
        }
        let re_solved = lp
            .engine_mut()
            .solve(solve::Request {
                budget: solve::Budget {
                    pivots: solve::Pivots::new(10_000),
                },
                cutoff: None,
                bound: solve::Bound::Each,
            })
            .unwrap();
        assert!(
            matches!(
                re_solved,
                outcome::Outcome::Optimal(_) | outcome::Outcome::Infeasible(_)
            ),
            "{re_solved:?}"
        );

        let small = fixture::Mixed::new(
            vec![(0, 1, int), (0, 1, int), (0, 3, int), (0, 2, int)],
            vec![
                (vec![2, 2, 0, 1], row::Range::AtMost(3)),
                (vec![0, 2, 2, -1], row::Range::AtMost(2)),
                (vec![1, 1, 1, 0], row::Range::AtLeast(1)),
            ],
        )
        .freed(vec![(2, bound::Side::Upper)]);
        let enumeration = fixture::Enumeration::new(&small);
        assert!(enumeration.feasible());
        let small_cuts = proposed.cuts(&small, &vertex::Vertex::new(vec![0.5, 0.5, 0.0, 0.0]));
        for cut in &small_cuts {
            assert!(enumeration.cut(cut).is_ok());
        }

        // One-sided finite lower bound with odd coefficients and doubly-free even column:
        // summing x0 + x1 + 2 x2 <= 2 and x0 + x1 - 2 x2 <= 1 gives 2 x0 + 2 x1 <= 3 -> x0 + x1 <= 1.
        let semi = fixture::Mixed::new(
            vec![(0, 3, int), (0, 1, int), (0, 2, int)],
            vec![
                (vec![1, 1, 2], row::Range::AtMost(2)),
                (vec![1, 1, -2], row::Range::AtMost(1)),
            ],
        )
        .freed(vec![
            (0, bound::Side::Upper),
            (2, bound::Side::Lower),
            (2, bound::Side::Upper),
        ]);
        let semi_enum = fixture::Enumeration::new(&semi);
        assert!(semi_enum.feasible());
        let semi_cuts = proposed.cuts(&semi, &vertex::Vertex::new(vec![0.75, 0.75, 0.0]));
        assert!(!semi_cuts.is_empty());
        for cut in &semi_cuts {
            assert_eq!(cut.family(), cut::Family::ZeroHalf);
            assert!(semi_enum.cut(cut).is_ok());
        }
    }

    #[test]
    fn class_bases_admit_unbounded_li_inequalities_and_exclude_even_rhs_equalities() {
        let int = column::Integrality::Integer;
        // x0, x1 >= 0 (upper Side::Free) with negative coefficients so Classifier sets Property::Unbounded:
        //   row 0: x0 - x1 <= 1 (inequality, Property::Unbounded -> admitted OneSidedInequality)
        //   row 1: x0 - x1 == 2 (even-RHS equality, Property::Unbounded -> excluded)
        //   row 2: x0 - x1 == 1 (odd-RHS equality, Property::Unbounded -> admitted OneSidedInequality)
        let mixed = fixture::Mixed::new(
            vec![(0, 4, int), (0, 4, int)],
            vec![
                (vec![1, -1], row::Range::AtMost(1)),
                (vec![1, -1], row::Range::Equal(2)),
                (vec![1, -1], row::Range::Equal(1)),
            ],
        )
        .freed(vec![(0, bound::Side::Upper), (1, bound::Side::Upper)]);
        let lp = mixed.lp();
        let boxes = fixture::Mixed::boxes(&lp);
        let problem = lp.formulation().problem();
        let classes =
            crate::lp::structure::classifier::Classifier::new(problem, &boxes, None).classes();
        let admissions: Vec<(u32, Option<base::ZeroHalfAdmission>)> = classes
            .sides()
            .iter()
            .map(|class| {
                (
                    class.row().get(),
                    base::ClassBases::zero_half_admission(problem, &boxes, class),
                )
            })
            .collect();
        assert!(admissions.contains(&(0, Some(base::ZeroHalfAdmission::OneSidedInequality))));
        assert!(!admissions.iter().any(|(r, a)| *r == 1 && a.is_some()));
        assert!(admissions.contains(&(2, Some(base::ZeroHalfAdmission::OneSidedInequality))));
    }

    #[test]
    fn li_negative_and_positive_coeff_zero_half_cuts_hold_and_sort_after_bounded() {
        let int = column::Integrality::Integer;
        // One-sided LI rows (x_j >= 0, upper Side::Free) with mixed positive and negative odd
        // coefficients: never selects Shift::Upper on Side::Free and stays valid on every feasible
        // integer assignment.
        let mixed = fixture::Mixed::new(
            vec![(0, 4, int), (0, 4, int), (0, 4, int)],
            vec![
                (vec![1, -1, 2], row::Range::AtMost(1)),
                (vec![1, 1, -2], row::Range::AtMost(0)),
            ],
        )
        .freed(vec![
            (0, bound::Side::Upper),
            (1, bound::Side::Upper),
            (2, bound::Side::Upper),
        ]);
        let enumeration = fixture::Enumeration::new(&mixed);
        assert!(enumeration.feasible());
        let proposed = fixture::Proposed::new(BTreeMap::from([(
            base::BasePurpose::ZeroHalf,
            vec![
                base::BaseRecipe::row(core_row::Id::new(0), 1),
                base::BaseRecipe::row(core_row::Id::new(1), 1),
            ],
        )]));
        let point = vertex::Vertex::new(vec![0.5, 0.5, 0.5]);
        let cuts = proposed.cuts(&mixed, &point);
        assert!(
            !cuts.is_empty(),
            "expected ZeroHalf cut on LI mixed-sign rows"
        );
        for cut in &cuts {
            assert_eq!(cut.family(), cut::Family::ZeroHalf);
            enumeration.cut(cut).unwrap();
        }
        assert!(base::ZeroHalfAdmission::Bounded < base::ZeroHalfAdmission::OneSidedInequality);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(128))]

        #[test]
        fn proptest_zero_half_general_rows_never_cut_feasible_points(
            seed in 0_u64..10_000,
            free_upper in any::<bool>(),
            frac_choice in 0_u8..4,
        ) {
            let drawn = drawn::Mixed::draw(seed);
            if drawn.rows.is_empty() || drawn.continuous.len() > 2 {
                return Ok(());
            }
            let columns: Vec<(i64, i64, column::Integrality)> = drawn
                .integers
                .iter()
                .map(|(lo, hi)| (*lo, *hi, column::Integrality::Integer))
                .chain(
                    drawn
                        .continuous
                        .iter()
                        .map(|(lo, hi)| (*lo, *hi, column::Integrality::Continuous)),
                )
                .collect();
            let mut mixed = fixture::Mixed::new(columns, drawn.rows.clone());
            if free_upper && !drawn.integers.is_empty() {
                mixed = mixed.freed(vec![(0, bound::Side::Upper)]);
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
            let mut recipes = Vec::new();
            for row_idx in 0..mixed.rows().len() {
                if let Ok(id) = u32::try_from(row_idx) {
                    recipes.push(base::BaseRecipe::row(core_row::Id::new(id), 1));
                    recipes.push(base::BaseRecipe::row(core_row::Id::new(id), -1));
                }
            }
            let proposed = fixture::Proposed::new(BTreeMap::from([(
                base::BasePurpose::ZeroHalf,
                recipes,
            )]));
            for cut in proposed.cuts(&mixed, &vertex::Vertex::new(point)) {
                prop_assert_eq!(cut.family(), cut::Family::ZeroHalf);
                prop_assert!(
                    enumeration.cut(&cut).is_ok(),
                    "invalid zero-half cut {:?} for seed {}",
                    cut,
                    seed
                );
            }
        }
    }
}
