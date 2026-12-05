//! Reduce a mixed-integer problem at fixed integer values to its continuous columns and drive the completion LP in metered grain-sized chunks, because exact continuous completion must verify every integer-only row without rounding error while checking pace limits between chunks.

use std::cmp::Ordering;
use std::sync::Arc;

use num_bigint::{BigInt, Sign};
use num_rational::BigRational;
use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};

use milp_simplex::engine::settings;
use milp_simplex::{basis, column, counter, engine, outcome, row, solution, solve};

use crate::completion;
use crate::control::job;
use crate::lp::accounting;
use crate::model::column as core_column;
use crate::model::problem;
use crate::space::point;

/// Mixed-integer problem reduced to its continuous columns after fixing integer assignments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reduced {
    values: Vec<i64>,
    places: Vec<Option<usize>>,
    continuous: Vec<(core_column::Id, i64, i64)>,
    steering: Vec<milp_simplex::column::Steering>,
    lines: Vec<completion::Line>,
    boxes: completion::Boxes,
}

impl Reduced {
    /// Builds the reduced continuous-column system for `point`, or returns an immediate verdict.
    pub fn read(
        problem: &problem::MipProblem,
        point: &point::Point,
        boxes: completion::Boxes,
    ) -> Result<Reduced, completion::Verdict> {
        let values = point.values().to_vec();
        if values.len() != problem.columns().len() {
            return Err(completion::Verdict::Undecided);
        }
        let mut places: Vec<Option<usize>> = Vec::with_capacity(values.len());
        let mut continuous: Vec<(core_column::Id, i64, i64)> = Vec::new();
        let steered = match problem.boxed() {
            true => Vec::new(),
            false => problem.steering_bounds(),
        };
        let mut steering = Vec::new();
        for ((id, column), value) in problem.columns().iter().zip(&values) {
            let bounds = column.bounds();
            match column.integrality() {
                core_column::Integrality::Integer => {
                    let lower = column.lower().finite().is_none_or(|lower| lower <= *value);
                    let upper = column.upper().finite().is_none_or(|upper| *value <= upper);
                    if !lower || !upper {
                        return Err(completion::Verdict::Refuted);
                    }
                    places.push(None);
                }
                core_column::Integrality::Continuous => {
                    places.push(Some(continuous.len()));
                    let boxed = match problem.boxed() {
                        true => bounds,
                        false => steered
                            .get(id.slot())
                            .copied()
                            .and_then(Result::ok)
                            .ok_or(completion::Verdict::Undecided)?,
                    };
                    let limit = milp_simplex::column::Bounds::LIMIT;
                    let (lower, upper) = match boxes {
                        completion::Boxes::Limit if column.lower().is_free() => {
                            (-limit, boxed.upper())
                        }
                        completion::Boxes::Steering | completion::Boxes::Limit => {
                            (boxed.lower(), boxed.upper())
                        }
                    };
                    let upper = match boxes {
                        completion::Boxes::Limit if column.upper().is_free() => limit,
                        completion::Boxes::Steering | completion::Boxes::Limit => upper,
                    };
                    continuous.push((id, lower, upper));
                    if !problem.boxed() {
                        steering.push(milp_simplex::column::Steering {
                            lower: column.lower().is_free(),
                            upper: column.upper().is_free(),
                        });
                    }
                }
            }
        }

        let mut lines = Vec::new();
        for (_, row) in problem.rows().iter() {
            let mut fixed = 0_i128;
            let mut terms = Vec::new();
            let (mut reach_lower, mut reach_upper) = (Some(0_i128), Some(0_i128));
            for (column, a) in row.terms() {
                let place = places.get(column.slot()).copied().flatten();
                let value = values.get(column.slot()).copied();
                match (place, value) {
                    (Some(at), _) => {
                        let (_, lower, upper) = continuous
                            .get(at)
                            .copied()
                            .ok_or(completion::Verdict::Undecided)?;
                        let (from, to) = (
                            i128::from(*a) * i128::from(lower),
                            i128::from(*a) * i128::from(upper),
                        );
                        let (low, high) = (from.min(to), from.max(to));
                        // A free side reaches without end, so the reach that takes it is open.
                        let free = steering.get(at).copied().unwrap_or_default();
                        let (low_free, high_free) = match *a > 0 {
                            true => (free.lower, free.upper),
                            false => (free.upper, free.lower),
                        };
                        reach_lower = match (reach_lower, low_free) {
                            (Some(reach), false) => Some(
                                reach
                                    .checked_add(low)
                                    .ok_or(completion::Verdict::Undecided)?,
                            ),
                            _ => None,
                        };
                        reach_upper = match (reach_upper, high_free) {
                            (Some(reach), false) => Some(
                                reach
                                    .checked_add(high)
                                    .ok_or(completion::Verdict::Undecided)?,
                            ),
                            _ => None,
                        };
                        terms.push((at, *a));
                    }
                    (None, Some(value)) => {
                        fixed = fixed
                            .checked_add(i128::from(*a) * i128::from(value))
                            .ok_or(completion::Verdict::Undecided)?;
                    }
                    (None, None) => return Err(completion::Verdict::Undecided),
                }
            }
            let (lower, upper) = Reduced::sides(row.range());
            let lower = lower.map(|side| i128::from(side) - fixed);
            let upper = upper.map(|side| i128::from(side) - fixed);
            if terms.is_empty() {
                let meets =
                    lower.is_none_or(|side| side <= 0) && upper.is_none_or(|side| 0 <= side);
                if !meets {
                    return Err(completion::Verdict::Refuted);
                }
                continue;
            }
            let clip = |side: Option<i128>,
                        reach: Option<i128>,
                        tighter: fn(i128, i128) -> i128| match (side, reach)
            {
                (Some(side), Some(reach)) => Some(tighter(side, reach)),
                (side, None) => side,
                (None, reach) => reach,
            };
            let lower = clip(lower, reach_lower, i128::max);
            let upper = clip(upper, reach_upper, i128::min);
            if let (Some(lower), Some(upper)) = (lower, upper)
                && lower > upper
            {
                return Err(completion::Verdict::Refuted);
            }
            // A line open on both sides bounds nothing.
            if lower.is_none() && upper.is_none() {
                continue;
            }
            lines.push(completion::Line::new(terms, lower, upper));
        }

        Ok(Reduced {
            values,
            places,
            continuous,
            steering,
            lines,
            boxes,
        })
    }

    /// Returns `true` if continuous slot `at` is free on both sides and read open at engine limits.
    pub fn open(&self, at: usize) -> bool {
        let free = self.steering.get(at).copied().unwrap_or_default();

        self.boxes == completion::Boxes::Limit && free.lower && free.upper
    }

    /// Returns `(column_id, lower, upper)` triples for all continuous columns.
    pub fn continuous(&self) -> &[(core_column::Id, i64, i64)] {
        &self.continuous
    }

    /// Returns per-slot free-side steering flags for continuous columns.
    pub fn steering(&self) -> &[milp_simplex::column::Steering] {
        &self.steering
    }

    /// Returns the reduced rows over continuous columns.
    pub fn lines(&self) -> &[completion::Line] {
        &self.lines
    }

    /// Extracts continuous-column objective coefficients ordered by continuous slot.
    pub fn costs(&self, terms: &[(core_column::Id, i64)]) -> Vec<i64> {
        let mut costs: Vec<Option<i64>> = vec![None; self.continuous.len()];
        for (id, cost) in terms {
            let place = self.places.get(id.slot()).copied().flatten();
            if let Some(slot) = place.and_then(|at| costs.get_mut(at))
                && slot.is_none()
            {
                *slot = Some(*cost);
            }
        }

        costs.into_iter().map(|cost| cost.unwrap_or(0)).collect()
    }

    /// Returns the full exact rational point if `continuous` satisfies every box and line.
    pub fn met(&self, continuous: &[BigRational]) -> Option<Vec<BigRational>> {
        let boxed = continuous.len() == self.continuous.len()
            && self.continuous.iter().zip(continuous).enumerate().all(
                |(at, ((_, lower, upper), value))| {
                    let free = self.steering.get(at).copied().unwrap_or_default();
                    (free.lower || BigRational::from_integer(BigInt::from(*lower)) <= *value)
                        && (free.upper || *value <= BigRational::from_integer(BigInt::from(*upper)))
                },
            );
        if !boxed || !self.lines.iter().all(|line| line.meets(continuous)) {
            return None;
        }

        self.values
            .iter()
            .zip(&self.places)
            .map(|(value, place)| match place {
                Some(at) => continuous.get(*at).cloned(),
                None => Some(BigRational::from_integer(BigInt::from(*value))),
            })
            .collect()
    }

    // Fraction-free check over continuous column numerators sharing a positive common denominator,
    // constructing `BigRational` values only once every box and line passes.
    pub(crate) fn met_scaled(
        &self,
        numerators: &[BigInt],
        common_den: &BigInt,
    ) -> Option<Vec<BigRational>> {
        if !common_den.is_positive() || numerators.len() != self.continuous.len() {
            return None;
        }
        let den_one = common_den.is_one();
        let den_i128 = if den_one {
            Some(1_i128)
        } else {
            common_den.to_i128()
        };
        let mut scratch = BigInt::zero();
        let boxed = self.continuous.iter().zip(numerators).enumerate().all(
            |(at, ((_, lower, upper), num))| {
                let free = self.steering.get(at).copied().unwrap_or_default();
                if free.lower && free.upper {
                    return true;
                }
                let num_i128 = num.to_i128();
                let lower_ok = free.lower
                    || Reduced::cmp_num_scaled_bound(
                        (num, num_i128),
                        *lower,
                        common_den,
                        den_i128,
                        &mut scratch,
                    ) != Ordering::Less;
                if !lower_ok {
                    return false;
                }

                free.upper
                    || Reduced::cmp_num_scaled_bound(
                        (num, num_i128),
                        *upper,
                        common_den,
                        den_i128,
                        &mut scratch,
                    ) != Ordering::Greater
            },
        );
        if !boxed
            || !self
                .lines
                .iter()
                .all(|line| line.meets_scaled(numerators, common_den))
        {
            return None;
        }

        let continuous: Vec<BigRational> = if den_one {
            numerators
                .iter()
                .map(|num| BigRational::from_integer(num.clone()))
                .collect()
        } else {
            numerators
                .iter()
                .map(|num| {
                    if num.is_zero() {
                        BigRational::zero()
                    } else {
                        BigRational::new(num.clone(), common_den.clone())
                    }
                })
                .collect()
        };

        self.values
            .iter()
            .zip(&self.places)
            .map(|(value, place)| match place {
                Some(at) => continuous.get(*at).cloned(),
                None => Some(BigRational::from_integer(BigInt::from(*value))),
            })
            .collect()
    }

    fn cmp_num_scaled_bound(
        (num, num_i128): (&BigInt, Option<i128>),
        bound: i64,
        common_den: &BigInt,
        den_i128: Option<i128>,
        scratch: &mut BigInt,
    ) -> Ordering {
        if let Some(den) = den_i128
            && let Some(scaled) = i128::from(bound).checked_mul(den)
        {
            return match num_i128 {
                Some(n) => n.cmp(&scaled),
                None => match num.is_positive() {
                    true => Ordering::Greater,
                    false => Ordering::Less,
                },
            };
        }
        if bound == 0 {
            return match num.sign() {
                Sign::Minus => Ordering::Less,
                Sign::NoSign => Ordering::Equal,
                Sign::Plus => Ordering::Greater,
            };
        }
        if bound > 0 && !num.is_positive() {
            return Ordering::Less;
        }
        if bound < 0 && !num.is_negative() {
            return Ordering::Greater;
        }

        scratch.clone_from(common_den);
        *scratch *= bound;
        num.cmp(scratch)
    }

    /// Returns the rounded continuous coordinates taken directly from the candidate point.
    pub fn rounded(&self) -> Vec<BigRational> {
        self.continuous
            .iter()
            .map(|(id, _, _)| {
                BigRational::from_integer(BigInt::from(
                    self.values.get(id.slot()).copied().unwrap_or(0),
                ))
            })
            .collect()
    }

    fn sides(range: row::Range) -> (Option<i64>, Option<i64>) {
        match range {
            row::Range::Equal(value) => (Some(value), Some(value)),
            row::Range::AtLeast(value) => (Some(value), None),
            row::Range::AtMost(value) => (None, Some(value)),
            row::Range::Between(between) => (Some(between.lower()), Some(between.upper())),
        }
    }
}

// Outcome of reading an LP completion solve: either resolved or failed exact verification so a
// tighter-tolerance retry may run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExactRead {
    Done,
    Retry,
}

// The engine's run over a completion's reduced LP: one call under the solve's whole pivot cap,
// or, with a pace that meters, chunks of the pivots a grain holds whose budgets add up to that
// cap, the engine going on from where each stopped.
pub(super) struct Solving;

impl Solving {
    // The fewest pivots a chunk of a paced solve takes, so the engine's opening work is spread
    // over a chunk.
    const FLOOR: u32 = 16;

    // The engine's verdict on the reduced LP, undecided where it cannot be built or read
    // exactly or its whole cap ran out, stopped where the pace stopped it, and the engine's
    // counters.
    pub(super) fn solved(
        reduced: &Reduced,
        (costs, priced): (&[i64], bool),
        limit: u64,
        pace: &mut job::Pace,
    ) -> completion::Completed {
        let Some((model, columns, rows)) = completion::Completion::model(reduced, costs, priced)
        else {
            return completion::Completed::unsolved(completion::Verdict::Undecided);
        };
        let rules = settings::DualRules {
            raise: settings::Raise::Steps,
            devex: settings::Devex::Account,
            refactor: settings::Trigger::Amortised,
            scaling: settings::Scaling::Equilibrated,
            ..settings::DualRules::default()
        };
        let model = Arc::new(model);
        let primary = settings::Settings {
            dual: rules,
            ..settings::Settings::default()
        };
        let (verdict, mut counters, outcome) = Solving::run_with(
            &model,
            primary,
            (&columns, &rows),
            reduced,
            (costs, priced, limit),
            pace,
        );
        if outcome == ExactRead::Retry && (!pace.active() || pace.did() == job::Verdict::Go) {
            let mut strict = primary;
            strict.tolerances.feasibility.primal = 1e-12;
            strict.tolerances.feasibility.dual = 1e-12;
            let (retry_verdict, retry_counters, _) = Solving::run_with(
                &model,
                strict,
                (&columns, &rows),
                reduced,
                (costs, priced, limit),
                pace,
            );
            counters.pivots = counters.pivots.saturating_add(retry_counters.pivots);
            return completion::Completed::new(retry_verdict, counters);
        }

        completion::Completed::new(verdict, counters)
    }

    fn run_with(
        model: &Arc<milp_simplex::model::Model>,
        engine_settings: settings::Settings,
        (columns, rows): (&[column::Id], &[row::Id]),
        reduced: &Reduced,
        (costs, priced, limit): (&[i64], bool, u64),
        pace: &mut job::Pace,
    ) -> (completion::Verdict, counter::Counters, ExactRead) {
        let mut engine = engine::Engine::new(Arc::clone(model), engine_settings);
        let mut chunks = completion::Chunks::of(columns.len(), rows.len());
        let mut chunk = match pace.active() {
            true => Solving::FLOOR,
            false => chunks.cap(),
        };
        let verdict = loop {
            let before = engine.counters();
            let asked = chunks.asked(chunk);
            let request = solve::Request {
                budget: solve::Budget {
                    pivots: solve::Pivots::new(asked),
                },
                cutoff: None,
                bound: solve::Bound::Asked,
            };
            let solved = engine.solve(request);
            let budget = matches!(
                solved,
                Ok(outcome::Outcome::Unsolved(outcome::Unsolved {
                    cause: outcome::Cause::Budget,
                    ..
                }))
            );
            // An optimum's basis is taken now and read exactly only after the chunk's check,
            // so a stopped solve judges nothing.
            let read = match solved {
                Ok(outcome::Outcome::Infeasible(_)) => Err(completion::Verdict::Refuted),
                Ok(outcome::Outcome::Optimal(view)) => {
                    Solving::statuses(&view, (columns, rows)).ok_or(completion::Verdict::Undecided)
                }
                Ok(outcome::Outcome::Cutoff(_) | outcome::Outcome::Unsolved(_)) | Err(_) => {
                    Err(completion::Verdict::Undecided)
                }
            };
            if !pace.active() {
                break read;
            }
            let after = engine.counters();
            let counted = completion::Completion::tally(before, after);
            let pivots = accounting::Counted::between(before, after).pivots();
            pace.meter(counted);
            if pace.did() != job::Verdict::Go {
                break Err(completion::Verdict::Stopped);
            }
            if !chunks.took(asked, budget) {
                break read;
            }
            chunk = u32::try_from(pace.per_grain(counted, pivots.max(1)))
                .unwrap_or(u32::MAX)
                .max(Solving::FLOOR);
        };
        match verdict {
            Ok(statuses) => {
                match completion::Completion::read(&statuses, reduced, (costs, priced), limit) {
                    Some(verdict) => (verdict, engine.counters(), ExactRead::Done),
                    None => (
                        completion::Verdict::Undecided,
                        engine.counters(),
                        ExactRead::Retry,
                    ),
                }
            }
            Err(verdict) => (verdict, engine.counters(), ExactRead::Done),
        }
    }

    // The basis at the engine's optimum, each column's and row's status; none where one cannot
    // be read.
    fn statuses(
        view: &solution::View<'_>,
        (columns, rows): (&[column::Id], &[row::Id]),
    ) -> Option<(Vec<basis::Status>, Vec<basis::Status>)> {
        let columns: Vec<basis::Status> = columns
            .iter()
            .map(|id| view.status(*id))
            .collect::<Option<_>>()?;
        let rows: Vec<basis::Status> = rows
            .iter()
            .map(|id| view.row_status(*id))
            .collect::<Option<_>>()?;

        Some((columns, rows))
    }
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::Signed as _;

    use milp_simplex::column;

    use crate::completion::{self, reduced};
    use crate::model::column as core_column;

    fn single_column_reduced(
        lower: i64,
        upper: i64,
        steering: column::Steering,
    ) -> reduced::Reduced {
        reduced::Reduced {
            values: vec![0],
            places: vec![Some(0)],
            continuous: vec![(core_column::Id::new(0), lower, upper)],
            steering: vec![steering],
            lines: Vec::new(),
            boxes: completion::Boxes::Steering,
        }
    }

    fn reference_met_scaled(
        reduced: &reduced::Reduced,
        numerators: &[BigInt],
        common_den: &BigInt,
    ) -> Option<Vec<BigRational>> {
        if !common_den.is_positive() || numerators.len() != reduced.continuous.len() {
            return None;
        }
        let boxed = reduced.continuous.iter().zip(numerators).enumerate().all(
            |(at, ((_, lower, upper), num))| {
                let free = reduced.steering.get(at).copied().unwrap_or_default();
                (free.lower || BigInt::from(*lower) * common_den <= *num)
                    && (free.upper || *num <= BigInt::from(*upper) * common_den)
            },
        );
        if !boxed
            || !reduced
                .lines
                .iter()
                .all(|line| line.meets_scaled(numerators, common_den))
        {
            return None;
        }
        let rationals: Vec<BigRational> = numerators
            .iter()
            .map(|num| BigRational::new(num.clone(), common_den.clone()))
            .collect();

        reduced.met(&rationals)
    }

    #[test]
    fn met_scaled_matches_bigint_reference_across_extremes_and_steering() {
        let bounds = [
            (i64::MIN, i64::MAX),
            (i64::MIN, -1),
            (i64::MIN, 0),
            (0, i64::MAX),
            (1, i64::MAX),
            (0, 0),
            (-5, 7),
        ];
        let steerings = [
            column::Steering {
                lower: false,
                upper: false,
            },
            column::Steering {
                lower: true,
                upper: false,
            },
            column::Steering {
                lower: false,
                upper: true,
            },
            column::Steering {
                lower: true,
                upper: true,
            },
        ];
        let dens = [
            BigInt::from(0),
            BigInt::from(-3),
            BigInt::from(1),
            BigInt::from(7),
            BigInt::from(1_i128 << 64),
            BigInt::from((1_i128 << 64) + 1),
            BigInt::from(1_u8) << 200_usize,
        ];

        for &(lower, upper) in &bounds {
            for &steering in &steerings {
                let reduced = single_column_reduced(lower, upper, steering);
                for den in &dens {
                    let candidates = [
                        BigInt::from(0),
                        BigInt::from(1),
                        BigInt::from(-1),
                        BigInt::from(lower) * den - 1,
                        BigInt::from(lower) * den,
                        BigInt::from(lower) * den + 1,
                        BigInt::from(upper) * den - 1,
                        BigInt::from(upper) * den,
                        BigInt::from(upper) * den + 1,
                        BigInt::from(i128::MIN) - 1,
                        BigInt::from(i128::MAX) + 1,
                        -(BigInt::from(1_u8) << 300_usize),
                        BigInt::from(1_u8) << 300_usize,
                    ];
                    for num in &candidates {
                        let nums = [num.clone()];
                        let actual = reduced.met_scaled(&nums, den);
                        let expected = reference_met_scaled(&reduced, &nums, den);
                        assert_eq!(
                            actual, expected,
                            "mismatch for bounds=({lower}, {upper}) steering={steering:?} den={den} num={num}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn met_scaled_handles_mixed_columns_lines_and_multiword_scratch_reuse() {
        let reduced = reduced::Reduced {
            values: vec![4, 0, 0, 0],
            places: vec![None, Some(0), Some(1), Some(2)],
            continuous: vec![
                (core_column::Id::new(1), i64::MIN, i64::MAX),
                (core_column::Id::new(2), -3, 0),
                (core_column::Id::new(3), 0, i64::MAX),
            ],
            steering: vec![
                column::Steering {
                    lower: true,
                    upper: false,
                },
                column::Steering {
                    lower: false,
                    upper: true,
                },
                column::Steering {
                    lower: false,
                    upper: false,
                },
            ],
            lines: vec![completion::Line::new(
                vec![(0, 1), (1, 1), (2, 1)],
                Some(-10),
                Some(10),
            )],
            boxes: completion::Boxes::Steering,
        };

        let one = BigInt::from(1);
        let nums_one = [BigInt::from(-5), BigInt::from(2), BigInt::from(3)];
        assert_eq!(
            reduced.met_scaled(&nums_one, &one),
            reference_met_scaled(&reduced, &nums_one, &one)
        );
        assert!(reduced.met_scaled(&nums_one, &one).is_some());

        let big_den = BigInt::from(1_u8) << 180_usize;
        let nums_big = [
            BigInt::from(i64::MIN) * &big_den - 1,
            BigInt::from(0),
            BigInt::from(i64::MAX) * &big_den,
        ];
        // Line sum would exceed 10 here, so verify exact agreement with reference (`None`).
        assert_eq!(
            reduced.met_scaled(&nums_big, &big_den),
            reference_met_scaled(&reduced, &nums_big, &big_den)
        );

        let nums_big_feasible = [
            -(BigInt::from(2) * &big_den),
            BigInt::from(5) * &big_den,
            BigInt::from(2) * &big_den,
        ];
        assert_eq!(
            reduced.met_scaled(&nums_big_feasible, &big_den),
            reference_met_scaled(&reduced, &nums_big_feasible, &big_den)
        );
        assert!(reduced.met_scaled(&nums_big_feasible, &big_den).is_some());
    }
}
