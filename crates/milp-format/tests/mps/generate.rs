use proptest::prelude::*;
use proptest::sample;

use milp_core::raw;
use milp_exact::decimal;
use milp_format::mps;

// Names the writer and reader could confuse with their keywords, markers, values or bound sets.
const ROW_NAMES: [&str; 8] = [
    "'MARKER'", "RHS", "BND", "MARKER", "1", "-2", "'INTORG'", "N",
];
const COLUMN_NAMES: [&str; 8] = ["BND", "1", "2.5", "'MARKER'", "MARKER", "RHS", "UP", "-0"];
const MODEL_NAMES: [&str; 4] = ["", "M", "two words", "ünï"];

// Unique names, each a special name or, when none is picked or it is taken, the prefix and index.
fn names(
    count: usize,
    prefix: &'static str,
    specials: &'static [&'static str],
) -> BoxedStrategy<Vec<String>> {
    prop::collection::vec(prop::option::weighted(0.6, sample::select(specials)), count)
        .prop_map(move |picks| {
            let mut taken: Vec<String> = Vec::new();
            for (index, pick) in picks.into_iter().enumerate() {
                let name = pick
                    .map(str::to_owned)
                    .filter(|name| !taken.contains(name))
                    .unwrap_or_else(|| format!("{prefix}{index}"));
                taken.push(name);
            }
            taken
        })
        .boxed()
}

fn integer() -> BoxedStrategy<i64> {
    prop_oneof![
        6 => -9i64..=9,
        2 => any::<i64>(),
        1 => Just(i64::MIN),
        1 => Just(i64::MAX),
    ]
    .boxed()
}

fn nonzero() -> BoxedStrategy<i64> {
    integer()
        .prop_filter("a zero is dropped by the reader", |value| *value != 0)
        .boxed()
}

fn decimal() -> BoxedStrategy<decimal::Decimal> {
    (prop_oneof![-99i64..=99, any::<i64>()], -4i32..=4)
        .prop_map(|(mantissa, places)| decimal::Decimal::integer(mantissa).shifted(places).unwrap())
        .boxed()
}

fn nonzero_decimal() -> BoxedStrategy<decimal::Decimal> {
    decimal()
        .prop_filter("a zero entry is dropped by the reader", |value| {
            !value.is_zero()
        })
        .boxed()
}

fn index(count: usize) -> BoxedStrategy<usize> {
    if count == 0 {
        Just(0).boxed()
    } else {
        (0..count).boxed()
    }
}

fn values(
    rows: usize,
    value: BoxedStrategy<decimal::Decimal>,
    most: usize,
) -> BoxedStrategy<Vec<mps::Entry>> {
    let most = if rows == 0 { 0 } else { most };
    prop::collection::vec((index(rows), value), 0..=most)
        .prop_map(|pairs| {
            pairs
                .into_iter()
                .map(|(row, value)| mps::Entry { row, value })
                .collect()
        })
        .boxed()
}

fn bound(column: usize) -> BoxedStrategy<mps::Bound> {
    let valued = prop_oneof![
        Just(mps::Limit::Upper),
        Just(mps::Limit::Lower),
        Just(mps::Limit::Fixed),
        Just(mps::Limit::IntegerLower),
        Just(mps::Limit::IntegerUpper)
    ];
    let bare = prop_oneof![
        Just(mps::Limit::Free),
        Just(mps::Limit::Minus),
        Just(mps::Limit::Plus)
    ];
    prop_oneof![
        (valued, decimal()).prop_map(|(kind, value)| (kind, Some(value))),
        bare.prop_map(|kind| (kind, None)),
        prop::option::of(decimal()).prop_map(|value| (mps::Limit::Binary, value)),
    ]
    .prop_flat_map(move |(kind, value)| {
        index(column).prop_map(move |column| mps::Bound {
            column,
            kind,
            value: value.clone(),
        })
    })
    .boxed()
}

fn kind() -> BoxedStrategy<raw::RawVarKind> {
    prop_oneof![
        Just(raw::RawVarKind::Continuous),
        Just(raw::RawVarKind::Integer)
    ]
    .boxed()
}

// A model in the form the reader builds: unique names, no zero entry, a value on every UP, LO,
// FX, LI and UI bound and none on FR, MI and PL.
pub fn mps() -> BoxedStrategy<mps::Mps> {
    (0usize..=4, 0usize..=5)
        .prop_flat_map(|(rows, columns)| {
            let row_kind = prop_oneof![
                Just(mps::Kind::Free),
                Just(mps::Kind::Equal),
                Just(mps::Kind::Less),
                Just(mps::Kind::Greater),
            ];
            let column = (kind(), values(rows, nonzero_decimal(), 4));
            (
                sample::select(&MODEL_NAMES[..]),
                prop_oneof![Just(mps::Sense::Minimise), Just(mps::Sense::Maximise)],
                (
                    prop::collection::vec(row_kind, rows),
                    names(rows, "r", &ROW_NAMES),
                ),
                (
                    prop::collection::vec(column, columns),
                    names(columns, "c", &COLUMN_NAMES),
                ),
                values(rows, decimal(), 3),
                values(rows, decimal(), 3),
                prop::collection::vec(bound(columns), if columns == 0 { 0..=0 } else { 0..=6 }),
            )
        })
        .prop_map(
            |(name, sense, (kinds, row_names), (columns, column_names), rhs, ranges, bounds)| {
                let rows = kinds
                    .into_iter()
                    .zip(row_names)
                    .map(|(kind, name)| mps::Row { name, kind })
                    .collect();
                let columns = columns
                    .into_iter()
                    .zip(column_names)
                    .map(|((kind, entries), name)| mps::Column {
                        name,
                        kind,
                        entries,
                    })
                    .collect();
                mps::Mps::new(
                    name.to_owned(),
                    sense,
                    mps::Sections::new(rows, columns, rhs, ranges, bounds),
                )
            },
        )
        .boxed()
}

fn bounds() -> BoxedStrategy<(i64, i64)> {
    prop_oneof![
        integer().prop_map(|value| (value, value)),
        (integer(), integer()),
        (-9i64..=-1).prop_map(|upper| (0, upper)),
        (-9i64..=9, 1i64..=9).prop_map(|(lower, width)| (lower, lower + width)),
    ]
    .boxed()
}

fn terms(columns: usize) -> BoxedStrategy<Vec<(usize, decimal::Decimal)>> {
    prop::collection::vec(prop::option::weighted(0.5, nonzero()), columns)
        .prop_map(|values| {
            values
                .into_iter()
                .enumerate()
                .filter_map(|(column, value)| Some((column, decimal::Decimal::integer(value?))))
                .collect()
        })
        .boxed()
}

fn row_bounds() -> BoxedStrategy<(Option<decimal::Decimal>, Option<decimal::Decimal>)> {
    prop_oneof![
        integer().prop_map(|v| {
            let d = decimal::Decimal::integer(v);
            (Some(d.clone()), Some(d))
        }),
        integer().prop_map(|v| (Some(decimal::Decimal::integer(v)), None)),
        integer().prop_map(|v| (None, Some(decimal::Decimal::integer(v)))),
        (integer(), integer()).prop_map(|(a, b)| (
            Some(decimal::Decimal::integer(a.min(b))),
            Some(decimal::Decimal::integer(a.max(b))),
        )),
    ]
    .boxed()
}

// A `RawModel` in the form `mps::to_raw` lowers to: unique row and objective names, sorted
// nonzero terms, and valid row intervals.
pub fn raw_model() -> BoxedStrategy<raw::RawModel> {
    (0usize..=5, 0usize..=4, 0usize..=1)
        .prop_flat_map(|(columns, rows, objectives)| {
            (
                sample::select(&MODEL_NAMES[..]),
                (
                    prop::collection::vec((kind(), bounds()), columns),
                    names(columns, "c", &COLUMN_NAMES),
                ),
                (
                    prop::collection::vec((terms(columns), row_bounds()), rows),
                    names(rows + objectives, "r", &ROW_NAMES),
                ),
                prop::collection::vec(terms(columns), objectives),
            )
        })
        .prop_map(
            |(name, (columns, column_names), (rows, row_names), objectives)| {
                let (objective_names, row_names) = row_names.split_at(objectives.len());
                let raw_cols = columns
                    .into_iter()
                    .zip(column_names)
                    .map(|((kind, (lower, upper)), name)| {
                        raw::RawColumn::new(
                            name,
                            kind,
                            raw::RawBounds::new(
                                Some(decimal::Decimal::integer(lower)),
                                Some(decimal::Decimal::integer(upper)),
                            ),
                        )
                    })
                    .collect();
                let raw_rows = rows
                    .into_iter()
                    .zip(row_names)
                    .map(|((terms, (lower, upper)), name)| {
                        raw::RawRow::new(name.clone(), terms, lower, upper).unwrap()
                    })
                    .collect();
                let raw_objs = objectives
                    .into_iter()
                    .zip(objective_names)
                    .map(|(terms, name)| raw::RawObjective::minimize(name.clone(), terms))
                    .collect();

                raw::RawModel::new(name, raw_cols, raw_rows, raw_objs).unwrap()
            },
        )
        .boxed()
}
