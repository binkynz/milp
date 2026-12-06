#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use proptest::prelude::*;
use proptest::test_runner::{Config, FileFailurePersistence, RngSeed};

use milp_simplex::coefficient;
use milp_simplex::model::builder;
use milp_simplex::{column, objective, row, term};

const SEED: u64 = 0x5EED_0000_0000_0001;

#[derive(Clone, Copy, Debug)]
enum Sides {
    Equal(i64),
    AtLeast(i64),
    AtMost(i64),
    Between(i64, i64),
}

#[derive(Clone, Debug)]
enum Operation {
    Column {
        lower: i64,
        upper: i64,
    },
    Row {
        terms: Vec<(usize, i64)>,
        sides: Sides,
    },
    Objective {
        terms: Vec<(usize, i64)>,
    },
}

// Where a call failed: in one of the value constructors, or in the builder itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Failure {
    Bounds(column::BoundsError),
    Coefficient(coefficient::Error),
    Terms(term::Error),
    Range(row::BetweenError),
    Builder(builder::Error),
}

// The builder before and after its first objective, which have different types.
enum Stage {
    Pending(builder::Builder<builder::Pending>),
    Ready(builder::Builder<builder::Objectives>),
}

impl Stage {
    fn column(&mut self, bounds: column::Bounds) -> Result<column::Id, builder::Error> {
        match self {
            Stage::Pending(builder) => builder.column(bounds),
            Stage::Ready(builder) => builder.column(bounds),
        }
    }

    fn row(&mut self, terms: term::Terms, range: row::Range) -> Result<row::Id, builder::Error> {
        match self {
            Stage::Pending(builder) => builder.row(terms, range),
            Stage::Ready(builder) => builder.row(terms, range),
        }
    }

    fn objective(self, terms: term::Terms) -> (Stage, Result<objective::Id, builder::Error>) {
        match self {
            Stage::Pending(builder) => match builder.objective(terms) {
                Ok((builder, objective)) => (Stage::Ready(builder), Ok(objective)),
                Err(rejected) => {
                    let error = rejected.error();
                    (Stage::Pending(rejected.into_builder()), Err(error))
                }
            },
            Stage::Ready(mut builder) => {
                let built = builder.objective(terms);
                (Stage::Ready(builder), built)
            }
        }
    }
}

fn config() -> Config {
    Config {
        rng_seed: RngSeed::Fixed(SEED),
        failure_persistence: Some(Box::new(FileFailurePersistence::WithSource("regressions"))),
        ..Config::default()
    }
}

fn value() -> impl Strategy<Value = i64> {
    prop_oneof![
        -8_i64..8,
        Just(0),
        Just(i64::MIN),
        Just(i64::MAX),
        Just(1 << 40),
        Just((1 << 40) + 1),
        Just(-(1 << 40)),
        Just(1 << 46),
        Just((1 << 46) + 1),
        Just(-(1 << 46)),
        Just(1 << 53),
        Just((1 << 53) + 1),
        Just(-(1 << 53) - 1),
        any::<i64>(),
    ]
}

fn sides() -> impl Strategy<Value = Sides> {
    prop_oneof![
        value().prop_map(Sides::Equal),
        value().prop_map(Sides::AtLeast),
        value().prop_map(Sides::AtMost),
        (value(), value()).prop_map(|(lower, upper)| Sides::Between(lower, upper)),
    ]
}

fn terms() -> impl Strategy<Value = Vec<(usize, i64)>> {
    prop::collection::vec((0_usize..24, value()), 0..6)
}

fn operation() -> impl Strategy<Value = Operation> {
    prop_oneof![
        (value(), value()).prop_map(|(lower, upper)| Operation::Column { lower, upper }),
        (-4_i64..4, 0_i64..6).prop_map(|(lower, width)| Operation::Column {
            lower,
            upper: lower + width
        }),
        (terms(), sides()).prop_map(|(terms, sides)| Operation::Row { terms, sides }),
        terms().prop_map(|terms| Operation::Objective { terms }),
    ]
}

// A naive model of the contract of the value constructors and the builder: what every call must
// return, given the columns accepted so far. Values are checked in the order the test builds
// them: coefficients in input order, then the terms, then the range, then the builder.
#[derive(Clone, Debug, Default)]
struct Reference {
    columns: Vec<(i64, i64)>,
    rows: u32,
    objectives: u32,
}

impl Reference {
    const COEFFICIENT: u64 = 1 << 46;
    const BOUND: i64 = 1 << 53;

    fn column(&self, lower: i64, upper: i64) -> Result<(), Failure> {
        if let Some(value) = [lower, upper]
            .into_iter()
            .find(|value| value.unsigned_abs() > Reference::BOUND.unsigned_abs())
        {
            return Err(Failure::Bounds(column::BoundsError::BoundOutOfRange {
                value,
            }));
        }
        if lower > upper {
            return Err(Failure::Bounds(column::BoundsError::InvertedBounds {
                lower,
                upper,
            }));
        }
        Ok(())
    }

    fn terms(terms: &[(usize, i64)]) -> Result<(), Failure> {
        for &(_, value) in terms {
            if value == 0 {
                return Err(Failure::Coefficient(coefficient::Error::ZeroCoefficient));
            }
            if value.unsigned_abs() > Reference::COEFFICIENT {
                return Err(Failure::Coefficient(
                    coefficient::Error::CoefficientOutOfRange { value },
                ));
            }
        }

        let mut seen = Vec::new();
        for &(slot, _) in terms {
            if seen.contains(&slot) {
                return Err(Failure::Terms(term::Error::Duplicate {
                    column: Reference::id(slot),
                }));
            }
            seen.push(slot);
        }

        Ok(())
    }

    fn range(sides: Sides) -> Result<(), Failure> {
        match sides {
            Sides::Between(lower, upper) if lower > upper => {
                Err(Failure::Range(row::BetweenError::EmptyRange {
                    lower,
                    upper,
                }))
            }
            _ => Ok(()),
        }
    }

    // The builder sees the terms in column order, so the smallest unknown column is reported.
    fn activity(&self, terms: &[(usize, i64)]) -> Result<(i128, i128), Failure> {
        if let Some(slot) = terms
            .iter()
            .map(|&(slot, _)| slot)
            .filter(|&slot| slot >= self.columns.len())
            .min()
        {
            return Err(Failure::Builder(builder::Error::UnknownColumn {
                column: Reference::id(slot),
            }));
        }

        Ok(terms.iter().fold((0, 0), |(low, high), &(slot, value)| {
            let (lower, upper) = self.columns.get(slot).copied().unwrap();
            let at_lower = i128::from(value) * i128::from(lower);
            let at_upper = i128::from(value) * i128::from(upper);
            (low + at_lower.min(at_upper), high + at_lower.max(at_upper))
        }))
    }

    fn row(
        &self,
        terms: &[(usize, i64)],
        sides: Sides,
        range: Option<row::Range>,
    ) -> Result<(i64, i64), Failure> {
        Reference::terms(terms)?;
        Reference::range(sides)?;
        let range = range.unwrap();
        let (low, high) = self.activity(terms)?;
        let (lower, upper) = match sides {
            Sides::Equal(value) => (i128::from(value), i128::from(value)),
            Sides::AtLeast(value) => (i128::from(value), high),
            Sides::AtMost(value) => (low, i128::from(value)),
            Sides::Between(lower, upper) => (i128::from(lower), i128::from(upper)),
        };
        let (lower, upper) = (lower.max(low), upper.min(high));
        if lower > upper {
            return Err(Failure::Builder(builder::Error::UnreachableRange {
                range,
                activity_lower: low,
                activity_upper: high,
            }));
        }

        let limit = i128::from(Reference::BOUND);
        if !(-limit..=limit).contains(&lower) || !(-limit..=limit).contains(&upper) {
            return Err(Failure::Builder(builder::Error::RowNotRepresentable {
                range,
                activity_lower: low,
                activity_upper: high,
            }));
        }
        Ok((i64::try_from(lower).unwrap(), i64::try_from(upper).unwrap()))
    }

    fn objective(&self, terms: &[(usize, i64)]) -> Result<(), Failure> {
        Reference::terms(terms)?;
        let (low, high) = self.activity(terms)?;
        let limit = i128::from(Reference::BOUND);

        if low < -limit || high > limit {
            return Err(Failure::Builder(
                builder::Error::ObjectiveNotRepresentable {
                    objective: Reference::objective_id(self.objectives),
                },
            ));
        }
        Ok(())
    }

    fn id(slot: usize) -> column::Id {
        let mut builder = builder::Builder::new();
        let point = column::Bounds::new(0, 0).unwrap();
        let mut id = builder.column(point).unwrap();
        for _ in 0..slot {
            id = builder.column(point).unwrap();
        }
        id
    }

    fn objective_id(count: u32) -> objective::Id {
        let mut builder = builder::Builder::new();
        let column = builder.column(column::Bounds::new(0, 0).unwrap()).unwrap();
        let unit = || {
            term::Terms::new([(column, coefficient::Coefficient::try_from(1).unwrap())]).unwrap()
        };
        let (mut builder, mut id) = builder.objective(unit()).unwrap();
        for _ in 0..count {
            id = builder.objective(unit()).unwrap();
        }
        id
    }
}

// Builds the values the way a caller would, stopping at the first constructor that refuses.
fn values(
    pick: impl Fn(usize) -> column::Id,
    terms: &[(usize, i64)],
) -> Result<term::Terms, Failure> {
    let coefficients = terms
        .iter()
        .map(|&(slot, value)| {
            Ok((
                pick(slot),
                coefficient::Coefficient::try_from(value).map_err(Failure::Coefficient)?,
            ))
        })
        .collect::<Result<Vec<_>, Failure>>()?;

    term::Terms::new(coefficients).map_err(Failure::Terms)
}

fn range(sides: Sides) -> Result<row::Range, Failure> {
    match sides {
        Sides::Equal(value) => Ok(row::Range::Equal(value)),
        Sides::AtLeast(value) => Ok(row::Range::AtLeast(value)),
        Sides::AtMost(value) => Ok(row::Range::AtMost(value)),
        Sides::Between(lower, upper) => row::Range::between(lower, upper).map_err(Failure::Range),
    }
}

proptest! {
    #![proptest_config(config())]

    #[test]
    fn fuzzed_values_and_builder_input_match_the_reference(operations in prop::collection::vec(operation(), 0..40)) {
        // Ids minted by a second builder are the only way to name a column this builder never made.
        let mut foreign = builder::Builder::new();
        let unit = column::Bounds::new(0, 1).unwrap();
        let strangers = (0..24).map(|_| foreign.column(unit)).collect::<Result<Vec<column::Id>, _>>().unwrap();
        let mut stage = Stage::Pending(builder::Builder::new());
        let mut reference = Reference::default();
        let mut columns: Vec<column::Id> = Vec::new();

        for operation in operations {
            let pick = |slot: usize| columns.get(slot).or(strangers.get(slot)).copied().unwrap();
            match operation {
                Operation::Column { lower, upper } => {
                    let built = column::Bounds::new(lower, upper)
                        .map_err(Failure::Bounds)
                        .and_then(|bounds| stage.column(bounds).map_err(Failure::Builder));
                    prop_assert_eq!(built.map(|_| ()), reference.column(lower, upper));
                    if let Ok(column) = built {
                        prop_assert_eq!(column.get() as usize, columns.len());
                        columns.push(column);
                        reference.columns.push((lower, upper));
                    }
                }
                Operation::Row { terms, sides } => {
                    let built = values(pick, &terms).and_then(|line| {
                        let range = range(sides)?;
                        stage.row(line, range).map_err(Failure::Builder)
                    });
                    let expected = reference.row(&terms, sides, range(sides).ok());
                    prop_assert_eq!(built.map(|_| ()), expected.map(|_| ()));
                    if let Ok(row) = built {
                        prop_assert_eq!(row.get(), reference.rows);
                        reference.rows += 1;
                    }
                }
                Operation::Objective { terms } => {
                    let built = match values(pick, &terms) {
                        Ok(line) => {
                            let (next, built) = stage.objective(line);
                            stage = next;
                            built.map_err(Failure::Builder)
                        }
                        Err(failure) => Err(failure),
                    };
                    prop_assert_eq!(built.map(|_| ()), reference.objective(&terms));
                    if let Ok(objective) = built {
                        prop_assert_eq!(objective.get(), reference.objectives);
                        reference.objectives += 1;
                    }
                }
            }
        }

        match stage {
            Stage::Ready(builder) => {
                let model = builder.build();
                prop_assert!(reference.objectives > 0);
                prop_assert_eq!(model.columns() as usize, reference.columns.len());
                prop_assert_eq!(model.rows(), reference.rows);
                prop_assert_eq!(model.objectives(), reference.objectives);
            }
            Stage::Pending(_) => prop_assert_eq!(reference.objectives, 0),
        }
    }
}
