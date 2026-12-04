//! Exact proof-preserving boxing of free column sides implied by MPS constraint rows.
//!
//! Derives finite bounds for free variable sides strictly from row activity propagation in exact
//! rational arithmetic, recording the exact derivation order so downstream VIPR certificate
//! writers can replay each implied bound from earlier constraints.

pub mod pass {
    //! Exact rational activity propagation pass that bounds free column sides implied by rows.
    //!
    //! Iterates rows in file order to a deterministic fixed point using a CSR column-to-row adjacency
    //! table and an `i128`-buffered exact sum accumulator. Integer variables round inward; continuous
    //! variables round outward. Only implied bounds within `[-2^53, 2^53]` are adopted.

    use std::collections::{BTreeMap, BTreeSet};

    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

    use crate::entry::{BOUND_LIMIT, Side, boxing};
    use crate::instance;

    /// Fixed-point rational activity propagation state over rows touching at least one free column
    /// side.
    #[derive(Clone, Debug)]
    pub struct Pass {
        lower: Vec<Option<BigRational>>,
        upper: Vec<Option<BigRational>>,
        kinds: Vec<instance::Kind>,
        rows: Vec<boxing::Row>,
    }

    impl Pass {
        /// Creates an activity-propagation pass from initial column bounds, kinds, and constraint rows.
        pub fn new(
            lower: Vec<Option<BigRational>>,
            upper: Vec<Option<BigRational>>,
            kinds: Vec<instance::Kind>,
            rows: Vec<boxing::Row>,
        ) -> Pass {
            Pass {
                lower,
                upper,
                kinds,
                rows,
            }
        }

        pub(crate) fn run(self) -> boxing::Run {
            let mut pass = self;
            let free = pass
                .lower
                .iter()
                .chain(&pass.upper)
                .filter(|side| side.is_none())
                .count();
            let holding = Holders::build(pass.lower.len().max(pass.upper.len()), &pass.rows);
            let mut adopted = Vec::new();
            let mut rounds = boxing::Rounds::default();
            let mut visits = boxing::Visits::default();
            let mut due: BTreeSet<usize> = (0..pass.rows.len()).collect();
            for _ in 0..free.saturating_add(1) {
                rounds = rounds.next();
                let before = adopted.len();
                let mut later = BTreeSet::new();
                while let Some(at) = due.pop_first() {
                    let Some(row) = pass.rows.get(at) else {
                        continue;
                    };
                    visits = visits.read(row.terms().len());
                    let index = row.index();
                    let found = pass.read(row);
                    for ((column, side), value) in found {
                        let Some(value) = value
                            .to_i64()
                            .filter(|value| value.unsigned_abs() <= BOUND_LIMIT.unsigned_abs())
                        else {
                            continue;
                        };
                        let slot = match side {
                            Side::Lower => pass.lower.get_mut(column),
                            Side::Upper => pass.upper.get_mut(column),
                        };
                        if let Some(slot @ None) = slot {
                            *slot = Some(BigRational::from_integer(BigInt::from(value)));
                            adopted.push((column, side, value, index));
                            for &holder in holding.of(column) {
                                match holder > at {
                                    true => due.insert(holder),
                                    false => later.insert(holder),
                                };
                            }
                        }
                    }
                }
                if adopted.len() == before {
                    break;
                }
                due = later;
            }

            boxing::Run::new(adopted, rounds, visits)
        }

        fn read(&self, row: &boxing::Row) -> BTreeMap<(usize, Side), BigInt> {
            fn side_ref(sides: &[Option<BigRational>], column: usize) -> Option<&BigRational> {
                sides.get(column).and_then(Option::as_ref)
            }
            fn is_free(sides: &[Option<BigRational>], column: usize) -> bool {
                sides.get(column).is_some_and(Option::is_none)
            }

            let mut has_free = false;
            let mut least_inf = 0_usize;
            let mut most_inf = 0_usize;
            for (column, value) in row.terms() {
                if is_free(&self.lower, *column) || is_free(&self.upper, *column) {
                    has_free = true;
                }
                let has_lower = side_ref(&self.lower, *column).is_some();
                let has_upper = side_ref(&self.upper, *column).is_some();
                let (has_least, has_most) = match value.is_positive() {
                    true => (has_lower, has_upper),
                    false => (has_upper, has_lower),
                };
                if !has_least {
                    least_inf = least_inf.saturating_add(1);
                }
                if !has_most {
                    most_inf = most_inf.saturating_add(1);
                }
            }

            let need_upper = row.upper().is_some() && least_inf <= 1;
            let need_lower = row.lower().is_some() && most_inf <= 1;
            if !has_free || (!need_upper && !need_lower) {
                return BTreeMap::new();
            }

            let mut least_acc = ExactSum::default();
            let mut most_acc = ExactSum::default();
            for (column, value) in row.terms() {
                let lower = side_ref(&self.lower, *column);
                let upper = side_ref(&self.upper, *column);
                let (least_bound, most_bound) = match value.is_positive() {
                    true => (lower, upper),
                    false => (upper, lower),
                };
                if need_upper
                    && let Some(bound) = least_bound
                    && !bound.is_zero()
                {
                    least_acc.add_product(bound, value);
                }
                if need_lower
                    && let Some(bound) = most_bound
                    && !bound.is_zero()
                {
                    most_acc.add_product(bound, value);
                }
            }
            let least_total = need_upper.then(|| least_acc.finish());
            let most_total = need_lower.then(|| most_acc.finish());

            let mut found = BTreeMap::new();
            for (column, value) in row.terms() {
                let lower_free = is_free(&self.lower, *column);
                let upper_free = is_free(&self.upper, *column);
                if !lower_free && !upper_free {
                    continue;
                }
                let positive = value.is_positive();
                let lower = side_ref(&self.lower, *column);
                let upper = side_ref(&self.upper, *column);
                let (own_least, own_most) = match positive {
                    true => (lower, upper),
                    false => (upper, lower),
                };
                let bound_from = |row_side: Option<&BigRational>,
                                  total: Option<&BigRational>,
                                  inf: usize,
                                  own_bound: Option<&BigRational>|
                 -> Option<BigRational> {
                    let row_side = row_side?;
                    let total = total?;
                    let numerator = match (inf, own_bound) {
                        (0, Some(bound)) if bound.is_zero() => row_side - total,
                        (0, Some(bound)) => row_side - (total - bound * value),
                        (1, None) => row_side - total,
                        _ => return None,
                    };

                    Some(numerator / value)
                };

                let directions = [
                    (
                        row.upper(),
                        least_total.as_ref(),
                        least_inf,
                        own_least,
                        positive,
                    ),
                    (
                        row.lower(),
                        most_total.as_ref(),
                        most_inf,
                        own_most,
                        !positive,
                    ),
                ];
                for (row_side, total, inf, own_bound, upward) in directions {
                    let side = match upward {
                        true => Side::Upper,
                        false => Side::Lower,
                    };
                    let open = match side {
                        Side::Lower => lower_free,
                        Side::Upper => upper_free,
                    };
                    if open && let Some(bound) = bound_from(row_side, total, inf, own_bound) {
                        let rounded = self.rounded(*column, &bound, side);
                        Pass::keep(&mut found, (*column, side), rounded);
                    }
                }
            }

            found
        }

        fn rounded(&self, column: usize, bound: &BigRational, side: Side) -> BigInt {
            let kind = self
                .kinds
                .get(column)
                .copied()
                .unwrap_or(instance::Kind::Continuous);
            let up = match (kind, side) {
                (instance::Kind::Integer, Side::Lower)
                | (instance::Kind::Continuous, Side::Upper) => true,
                (instance::Kind::Integer, Side::Upper)
                | (instance::Kind::Continuous, Side::Lower) => false,
            };

            match up {
                true => bound.ceil().to_integer(),
                false => bound.floor().to_integer(),
            }
        }

        fn keep(found: &mut BTreeMap<(usize, Side), BigInt>, key: (usize, Side), value: BigInt) {
            let tighter = match (found.get(&key), key.1) {
                (None, _) => true,
                (Some(held), Side::Lower) => value > *held,
                (Some(held), Side::Upper) => value < *held,
            };
            if tighter {
                found.insert(key, value);
            }
        }
    }

    struct Holders {
        offsets: Vec<usize>,
        holders: Vec<usize>,
    }

    impl Holders {
        fn build(columns: usize, rows: &[boxing::Row]) -> Holders {
            let mut last_row = vec![None; columns];
            let mut counts = vec![0_usize; columns];
            for (at, row) in rows.iter().enumerate() {
                for &(column, _) in row.terms() {
                    if let Some(last) = last_row.get_mut(column)
                        && *last != Some(at)
                    {
                        *last = Some(at);
                        if let Some(count) = counts.get_mut(column) {
                            *count = count.saturating_add(1);
                        }
                    }
                }
            }

            let mut offsets = Vec::with_capacity(columns.saturating_add(1));
            offsets.push(0);
            let mut total = 0_usize;
            for &count in &counts {
                total = total.saturating_add(count);
                offsets.push(total);
            }

            last_row.fill(None);
            let mut cursor: Vec<usize> = offsets.iter().take(columns).copied().collect();
            let mut holders = vec![0_usize; total];
            for (at, row) in rows.iter().enumerate() {
                for &(column, _) in row.terms() {
                    if let Some(last) = last_row.get_mut(column)
                        && *last != Some(at)
                    {
                        *last = Some(at);
                        if let Some(pos) = cursor.get_mut(column)
                            && let Some(slot) = holders.get_mut(*pos)
                        {
                            *slot = at;
                            *pos = pos.saturating_add(1);
                        }
                    }
                }
            }

            Holders { offsets, holders }
        }

        fn of(&self, column: usize) -> &[usize] {
            let Some(start) = self.offsets.get(column).copied() else {
                return &[];
            };
            let Some(end) = self.offsets.get(column.saturating_add(1)).copied() else {
                return &[];
            };

            self.holders.get(start..end).unwrap_or_default()
        }
    }

    #[derive(Default)]
    struct ExactSum {
        small: i128,
        big: Option<BigInt>,
        frac: Option<BigRational>,
    }

    impl ExactSum {
        fn add_product(&mut self, bound: &BigRational, coeff: &BigRational) {
            if bound.is_zero() || coeff.is_zero() {
                return;
            }
            if bound.is_integer() && coeff.is_integer() {
                if let (Some(b_i128), Some(c_i128)) =
                    (bound.numer().to_i128(), coeff.numer().to_i128())
                    && let Some(prod) = b_i128.checked_mul(c_i128)
                {
                    if let Some(sum) = self.small.checked_add(prod) {
                        self.small = sum;
                        return;
                    }
                    let spilled = BigInt::from(self.small) + BigInt::from(prod);
                    self.small = 0;
                    self.add_big_int(spilled);
                    return;
                }
                self.add_big_int(bound.numer() * coeff.numer());
                return;
            }
            let prod = bound * coeff;
            match &mut self.frac {
                Some(acc) => *acc += prod,
                None => self.frac = Some(prod),
            }
        }

        fn add_big_int(&mut self, value: BigInt) {
            match &mut self.big {
                Some(acc) => *acc += value,
                None => self.big = Some(value),
            }
        }

        fn finish(self) -> BigRational {
            let mut int_big = self.big;
            if self.small != 0 {
                let small = BigInt::from(self.small);
                match &mut int_big {
                    Some(big) => *big += small,
                    None => int_big = Some(small),
                }
            }
            match (self.frac, int_big) {
                (Some(frac), Some(big)) => frac + BigRational::from_integer(big),
                (Some(frac), None) => frac,
                (None, Some(big)) => BigRational::from_integer(big),
                (None, None) => BigRational::zero(),
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use std::collections::BTreeMap;

        use num_bigint::BigInt;
        use num_rational::BigRational;
        use num_traits::Signed as _;

        use crate::entry::Side;
        use crate::entry::boxing::{self, pass};
        use crate::instance;

        fn rat(n: i128, d: i128) -> BigRational {
            BigRational::new(BigInt::from(n), BigInt::from(d))
        }

        fn reference_read(
            state: &pass::Pass,
            row: &boxing::Row,
        ) -> BTreeMap<(usize, Side), BigInt> {
            let side =
                |sides: &[Option<BigRational>], column: usize| sides.get(column).cloned().flatten();
            let extremes: Vec<(Option<BigRational>, Option<BigRational>)> = row
                .terms()
                .iter()
                .map(|(column, value)| {
                    let low = side(&state.lower, *column).map(|bound| bound * value);
                    let high = side(&state.upper, *column).map(|bound| bound * value);
                    match value.is_positive() {
                        true => (low, high),
                        false => (high, low),
                    }
                })
                .collect();
            let least = boxing::Activity::of(extremes.iter().map(|(least, _)| least.as_ref()));
            let most = boxing::Activity::of(extremes.iter().map(|(_, most)| most.as_ref()));
            let mut found = BTreeMap::new();

            for ((column, value), (own_least, own_most)) in row.terms().iter().zip(&extremes) {
                let free =
                    |sides: &[Option<BigRational>]| sides.get(*column).is_some_and(Option::is_none);
                if !free(&state.lower) && !free(&state.upper) {
                    continue;
                }
                let positive = value.is_positive();
                let from_upper = row
                    .upper()
                    .zip(least.without(own_least.as_ref()))
                    .map(|(side, rest)| ((side - rest) / value, positive));
                let from_lower = row
                    .lower()
                    .zip(most.without(own_most.as_ref()))
                    .map(|(side, rest)| ((side - rest) / value, !positive));
                for (bound, upward) in [from_upper, from_lower].into_iter().flatten() {
                    let side = match upward {
                        true => Side::Upper,
                        false => Side::Lower,
                    };
                    let open = match side {
                        Side::Lower => free(&state.lower),
                        Side::Upper => free(&state.upper),
                    };
                    if open {
                        let rounded = state.rounded(*column, &bound, side);
                        pass::Pass::keep(&mut found, (*column, side), rounded);
                    }
                }
            }

            found
        }

        #[test]
        fn read_agrees_with_activity_of_across_fractions_zeros_negatives_and_big_ints() {
            let huge: BigInt = BigInt::from(1_i128) << 100_u32;
            let max_i128 = BigRational::from_integer(BigInt::from(i128::MAX));
            let huge_rat = BigRational::from_integer(huge.clone());

            let cases: Vec<(pass::Pass, boxing::Row)> = vec![
                (
                    pass::Pass::new(
                        vec![Some(rat(0, 1)), Some(rat(-5, 3)), None, Some(rat(0, 1))],
                        vec![None, Some(rat(7, 2)), Some(rat(4, 1)), Some(rat(9, 4))],
                        vec![
                            instance::Kind::Integer,
                            instance::Kind::Continuous,
                            instance::Kind::Integer,
                            instance::Kind::Continuous,
                        ],
                        Vec::new(),
                    ),
                    boxing::Row::new(
                        0,
                        (Some(rat(-11, 5)), Some(rat(17, 3))),
                        vec![
                            (0, rat(3, 2)),
                            (1, rat(-7, 4)),
                            (2, rat(-2, 3)),
                            (3, rat(5, 6)),
                        ],
                    ),
                ),
                (
                    pass::Pass::new(
                        vec![Some(rat(0, 1)), None, Some(rat(0, 1))],
                        vec![Some(rat(0, 1)), Some(rat(5, 1)), Some(rat(0, 1))],
                        vec![
                            instance::Kind::Continuous,
                            instance::Kind::Integer,
                            instance::Kind::Continuous,
                        ],
                        Vec::new(),
                    ),
                    boxing::Row::new(
                        1,
                        (Some(rat(-3, 2)), Some(rat(9, 2))),
                        vec![(0, rat(7, 1)), (1, rat(-2, 1)), (2, rat(-5, 3))],
                    ),
                ),
                (
                    pass::Pass::new(
                        vec![None, Some(rat(1, 2))],
                        vec![Some(rat(5, 1)), Some(rat(3, 2))],
                        vec![instance::Kind::Integer, instance::Kind::Continuous],
                        Vec::new(),
                    ),
                    boxing::Row::new(
                        2,
                        (Some(rat(-10, 1)), Some(rat(20, 1))),
                        vec![(0, rat(2, 1)), (0, rat(-3, 1)), (1, rat(-4, 1))],
                    ),
                ),
                (
                    pass::Pass::new(
                        vec![
                            Some(max_i128.clone()),
                            Some(huge_rat.clone()),
                            None,
                            Some(rat(-3, 7)),
                        ],
                        vec![
                            Some(max_i128),
                            Some(huge_rat.clone()),
                            Some(rat(10, 1)),
                            Some(rat(11, 5)),
                        ],
                        vec![
                            instance::Kind::Continuous,
                            instance::Kind::Continuous,
                            instance::Kind::Integer,
                            instance::Kind::Continuous,
                        ],
                        Vec::new(),
                    ),
                    boxing::Row::new(
                        3,
                        (
                            Some(BigRational::from_integer(&huge * &huge + BigInt::from(5))),
                            Some(BigRational::from_integer(&huge * &huge + BigInt::from(100))),
                        ),
                        vec![
                            (0, rat(2, 1)),
                            (1, huge_rat),
                            (2, rat(-3, 2)),
                            (3, rat(-7, 3)),
                        ],
                    ),
                ),
                (
                    pass::Pass::new(
                        vec![None, None],
                        vec![None, None],
                        vec![instance::Kind::Continuous, instance::Kind::Continuous],
                        Vec::new(),
                    ),
                    boxing::Row::new(
                        4,
                        (Some(rat(0, 1)), Some(rat(10, 1))),
                        vec![(0, rat(1, 1)), (1, rat(-1, 1))],
                    ),
                ),
                (
                    pass::Pass::new(
                        vec![Some(rat(0, 1)), Some(rat(1, 1))],
                        vec![Some(rat(2, 1)), Some(rat(3, 1))],
                        vec![instance::Kind::Integer, instance::Kind::Integer],
                        Vec::new(),
                    ),
                    boxing::Row::new(
                        5,
                        (Some(rat(0, 1)), Some(rat(10, 1))),
                        vec![(0, rat(1, 1)), (1, rat(2, 1))],
                    ),
                ),
            ];

            for (state, row) in &cases {
                assert_eq!(state.read(row), reference_read(state, row));
            }
        }

        #[test]
        fn run_csr_holders_deduplicates_terms_and_propagates_across_rounds() {
            let state = pass::Pass::new(
                vec![Some(rat(0, 1)), Some(rat(1, 1))],
                vec![None, None],
                vec![instance::Kind::Integer, instance::Kind::Integer],
                vec![
                    boxing::Row::new(
                        10,
                        (None, Some(rat(10, 1))),
                        vec![(0, rat(1, 1)), (1, rat(-1, 1))],
                    ),
                    boxing::Row::new(
                        20,
                        (None, Some(rat(11, 1))),
                        vec![(1, rat(1, 1)), (1, rat(2, 1))],
                    ),
                ],
            );

            let run = state.run();
            assert_eq!(
                run.adopted(),
                &[(1, Side::Upper, 5, 20), (0, Side::Upper, 15, 10)]
            );
            assert_eq!(run.rounds().get(), 3);
            assert_eq!(run.visits().get(), 10);
        }
    }
}

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::Zero as _;

use milp_exact::decimal;

use crate::entry::{self, Side};
use crate::instance;
use crate::mps;

/// Result of boxing free column sides implied by an MPS file's constraint rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Boxing {
    before: usize,
    adopted: Vec<entry::Adopted>,
    order: Vec<(usize, Side, i64, usize)>,
    left: Vec<(String, Side)>,
    lines: Vec<mps::Bound>,
    rounds: Rounds,
    visits: Visits,
}

impl Boxing {
    /// Runs exact activity propagation over `read` under `integrality` to bound free sides.
    pub fn of(read: &mps::Mps, integrality: entry::Integrality) -> Result<Boxing, entry::Error> {
        let boxes = read.boxes()?;
        let free =
            |boxes: &[(Option<decimal::Decimal>, Option<decimal::Decimal>)]| -> Vec<(usize, Side)> {
                boxes
                    .iter()
                    .enumerate()
                    .flat_map(|(column, (lower, upper))| {
                        [
                            lower.is_none().then_some((column, Side::Lower)),
                            upper.is_none().then_some((column, Side::Upper)),
                        ]
                    })
                    .flatten()
                    .collect()
            };
        let before = free(&boxes);
        if before.is_empty() {
            return Ok(Boxing {
                before: 0,
                adopted: Vec::new(),
                order: Vec::new(),
                left: Vec::new(),
                lines: Vec::new(),
                rounds: Rounds::default(),
                visits: Visits::default(),
            });
        }

        let run = Boxing::pass(read, &boxes, &before, integrality)?.run();
        let found = run.adopted();
        let name = |column: usize| {
            read.columns()
                .get(column)
                .map_or_else(String::new, |listed| listed.name.clone())
        };
        let row = |index: usize| {
            read.rows()
                .get(index)
                .map_or_else(String::new, |listed| listed.name.clone())
        };
        let values: BTreeMap<(usize, Side), i64> = found
            .iter()
            .map(|(column, side, value, _)| ((*column, *side), *value))
            .collect();
        let boxed: Vec<(Option<decimal::Decimal>, Option<decimal::Decimal>)> = boxes
            .iter()
            .enumerate()
            .map(|(column, (lower, upper))| {
                let adopted = |wanted: Side| {
                    values
                        .get(&(column, wanted))
                        .map(|value| decimal::Decimal::integer(*value))
                };
                (
                    lower.clone().or_else(|| adopted(Side::Lower)),
                    upper.clone().or_else(|| adopted(Side::Upper)),
                )
            })
            .collect();
        let columns: BTreeSet<usize> = found.iter().map(|(column, ..)| *column).collect();
        // Emit upper bound before lower bound so a negative upper bound does not clear the lower.
        let lines = columns
            .iter()
            .filter_map(|column| boxed.get(*column).map(|sides| (*column, sides)))
            .flat_map(|(column, (lower, upper))| {
                [
                    upper.clone().map(|value| (mps::Limit::Upper, value)),
                    lower.clone().map(|value| (mps::Limit::Lower, value)),
                ]
                .into_iter()
                .flatten()
                .map(move |(kind, value)| mps::Bound {
                    column,
                    kind,
                    value: Some(value),
                })
            })
            .collect();
        let mut adopted: Vec<&(usize, Side, i64, usize)> = found.iter().collect();
        adopted.sort_by_key(|(column, side, _, _)| (*column, *side));

        Ok(Boxing {
            before: before.len(),
            adopted: adopted
                .into_iter()
                .map(|(column, side, value, at)| {
                    entry::Adopted::new(name(*column), *side, *value, row(*at))
                })
                .collect(),
            order: found.to_vec(),
            left: free(&boxed)
                .into_iter()
                .map(|(column, side)| (name(column), side))
                .collect(),
            lines,
            rounds: run.rounds(),
            visits: run.visits(),
        })
    }

    /// Number of free column sides present before propagation.
    pub fn before(&self) -> usize {
        self.before
    }

    /// Adopted bounds sorted by column index and side.
    pub fn adopted(&self) -> &[entry::Adopted] {
        &self.adopted
    }

    /// Adopted bounds in derivation order as `(column_index, side, value, row_index)`.
    pub fn order(&self) -> &[(usize, Side, i64, usize)] {
        &self.order
    }

    /// Total propagation rounds executed (including the terminal fixed-point round).
    pub fn rounds(&self) -> Rounds {
        self.rounds
    }

    /// Total row-term visits executed across all rounds.
    pub fn visits(&self) -> Visits {
        self.visits
    }

    /// Column sides still unbounded after propagation, in column order.
    pub fn left(&self) -> &[(String, Side)] {
        &self.left
    }

    /// Returns a cloned MPS model with adopted bound lines appended, or `None` if nothing changed.
    pub fn boxed(&self, read: &mps::Mps) -> Option<mps::Mps> {
        (!self.lines.is_empty()).then(|| {
            read.clone()
                .with_bounds(read.bounds().iter().chain(&self.lines).cloned().collect())
        })
    }

    fn pass(
        read: &mps::Mps,
        boxes: &[(Option<decimal::Decimal>, Option<decimal::Decimal>)],
        free: &[(usize, Side)],
        integrality: entry::Integrality,
    ) -> Result<pass::Pass, entry::Error> {
        let sides = read.sides()?;
        let constraint = |index: usize| {
            read.rows()
                .get(index)
                .is_some_and(|listed| listed.kind != mps::Kind::Free)
                && sides
                    .get(index)
                    .is_some_and(|(lower, upper)| lower.is_some() || upper.is_some())
        };
        let row_count = read.rows().len();
        let mut in_pass = vec![false; row_count];
        for (column, _) in free {
            if let Some(listed) = read.columns().get(*column) {
                for entry in &listed.entries {
                    if let Some(flag) = in_pass.get_mut(entry.row)
                        && !*flag
                        && constraint(entry.row)
                    {
                        *flag = true;
                    }
                }
            }
        }
        let mut row_slot: Vec<Option<usize>> = vec![None; row_count];
        let mut terms: Vec<(usize, Vec<(usize, BigRational)>)> = Vec::new();
        for (index, included) in in_pass.iter().enumerate() {
            if *included {
                if let Some(slot) = row_slot.get_mut(index) {
                    *slot = Some(terms.len());
                }
                terms.push((index, Vec::new()));
            }
        }
        for (column, listed) in read.columns().iter().enumerate() {
            for entry in listed.entries.iter().filter(|entry| !entry.value.is_zero()) {
                if let Some(slot) = row_slot.get(entry.row).copied().flatten()
                    && let Some((_, row)) = terms.get_mut(slot)
                {
                    row.push((column, entry.value.rational()));
                }
            }
        }
        let exact = |side: &Option<decimal::Decimal>| side.as_ref().map(decimal::Decimal::rational);
        let kinds = match integrality {
            entry::Integrality::Kept => read.kinds(),
            entry::Integrality::Relaxed => {
                vec![instance::Kind::Continuous; read.columns().len()]
            }
        };

        Ok(pass::Pass::new(
            boxes.iter().map(|(lower, _)| exact(lower)).collect(),
            boxes.iter().map(|(_, upper)| exact(upper)).collect(),
            kinds,
            terms
                .into_iter()
                .map(|(index, terms)| {
                    let (lower, upper) = sides.get(index).cloned().unwrap_or((None, None));
                    Row::new(index, (exact(&lower), exact(&upper)), terms)
                })
                .collect(),
        ))
    }
}

/// One extreme of a row's activity over column boxes, separating finite sum and infinite count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Activity {
    finite: BigRational,
    infinite: usize,
}

impl Activity {
    /// Accumulates finite contributions and counts infinite (`None`) contributions.
    pub fn of<'c>(contributions: impl Iterator<Item = Option<&'c BigRational>>) -> Activity {
        contributions.fold(
            Activity {
                finite: BigRational::zero(),
                infinite: 0,
            },
            |activity, contribution| match contribution {
                Some(value) => Activity {
                    finite: activity.finite + value,
                    ..activity
                },
                None => Activity {
                    infinite: activity.infinite.saturating_add(1),
                    ..activity
                },
            },
        )
    }

    /// Returns the extreme of all other terms excluding `own`, or `None` if another term is
    /// infinite.
    pub fn without(&self, own: Option<&BigRational>) -> Option<BigRational> {
        match (self.infinite, own) {
            (0, Some(own)) => Some(&self.finite - own),
            (1, None) => Some(self.finite.clone()),
            _ => None,
        }
    }
}

/// Number of activity-propagation rounds run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Rounds(usize);

impl Rounds {
    /// Creates a round counter.
    pub fn new(rounds: usize) -> Rounds {
        Rounds(rounds)
    }

    /// Returns the raw round count.
    pub fn get(self) -> usize {
        self.0
    }

    /// Returns the incremented round count.
    pub fn next(self) -> Rounds {
        Rounds(self.0.saturating_add(1))
    }
}

/// Exact rational representation of one constraint row read by the boxing pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    index: usize,
    lower: Option<BigRational>,
    upper: Option<BigRational>,
    terms: Vec<(usize, BigRational)>,
}

impl Row {
    /// Creates a row record with file `index`, optional `(lower, upper)` sides, and nonzero terms.
    pub fn new(
        index: usize,
        (lower, upper): (Option<BigRational>, Option<BigRational>),
        terms: Vec<(usize, BigRational)>,
    ) -> Row {
        Row {
            index,
            lower,
            upper,
            terms,
        }
    }

    /// Row index in the originating MPS file.
    pub fn index(&self) -> usize {
        self.index
    }

    /// Exact lower side of the row, if any.
    pub fn lower(&self) -> Option<&BigRational> {
        self.lower.as_ref()
    }

    /// Exact upper side of the row, if any.
    pub fn upper(&self) -> Option<&BigRational> {
        self.upper.as_ref()
    }

    /// Nonzero `(column_index, coefficient)` terms.
    pub fn terms(&self) -> &[(usize, BigRational)] {
        &self.terms
    }
}

/// Count of row terms inspected by the boxing pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Visits(usize);

impl Visits {
    /// Creates a term-visit counter.
    pub fn new(visits: usize) -> Visits {
        Visits(visits)
    }

    /// Returns the raw visit count.
    pub fn get(self) -> usize {
        self.0
    }

    /// Adds `terms` inspected entries to the visit counter.
    pub fn read(self, terms: usize) -> Visits {
        Visits(self.0.saturating_add(terms))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Run {
    adopted: Vec<(usize, Side, i64, usize)>,
    rounds: Rounds,
    visits: Visits,
}

impl Run {
    pub(crate) fn new(
        adopted: Vec<(usize, Side, i64, usize)>,
        rounds: Rounds,
        visits: Visits,
    ) -> Run {
        Run {
            adopted,
            rounds,
            visits,
        }
    }

    pub(crate) fn adopted(&self) -> &[(usize, Side, i64, usize)] {
        &self.adopted
    }

    pub(crate) fn rounds(&self) -> Rounds {
        self.rounds
    }

    pub(crate) fn visits(&self) -> Visits {
        self.visits
    }
}
