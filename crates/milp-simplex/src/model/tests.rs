use std::sync;

use crate::index::Key as _;
use crate::model::{
    self, column, objective, row, {builder, fixture},
};
use crate::slot;

const BOUND: i64 = column::Bounds::LIMIT;

#[test]
fn a_clipped_row_beyond_the_magnitude_limit_is_not_representable() {
    let mut builder = builder::Builder::new();
    let x = builder.column(fixture::bounds(0, BOUND)).unwrap();

    assert_eq!(
        builder.row(fixture::terms([(x, 2)]), row::Range::AtLeast(0)),
        Err(builder::Error::RowNotRepresentable {
            range: row::Range::AtLeast(0),
            activity_lower: 0,
            activity_upper: 2 * i128::from(BOUND),
        })
    );
    assert_eq!(
        builder.row(fixture::terms([(x, 2)]), fixture::between(0, BOUND)),
        Ok(row::Id::new(0))
    );
}

#[test]
fn unknown_column() {
    let mut donor = builder::Builder::new();
    let _ = donor.column(fixture::bounds(0, 1)).unwrap();
    let foreign = donor.column(fixture::bounds(0, 1)).unwrap();
    let mut builder = builder::Builder::new();
    let x = builder.column(fixture::bounds(0, 1)).unwrap();

    assert_eq!(
        builder.row(
            fixture::terms([(x, 1), (foreign, 1)]),
            row::Range::AtMost(1)
        ),
        Err(builder::Error::UnknownColumn { column: foreign })
    );
    assert_eq!(
        builder
            .objective(fixture::terms([(foreign, 1)]))
            .unwrap_err()
            .error(),
        builder::Error::UnknownColumn { column: foreign }
    );
}

#[test]
fn unreachable_range_for_a_covering_row_with_no_terms() {
    let mut builder = builder::Builder::new();

    assert_eq!(
        builder.row(fixture::terms([]), row::Range::AtLeast(1)),
        Err(builder::Error::UnreachableRange {
            range: row::Range::AtLeast(1),
            activity_lower: 0,
            activity_upper: 0,
        })
    );
}

#[test]
fn unreachable_range() {
    let mut builder = builder::Builder::new();
    let x = builder.column(fixture::bounds(0, 1)).unwrap();
    let y = builder.column(fixture::bounds(-1, 1)).unwrap();

    assert_eq!(
        builder.row(fixture::terms([(x, 2), (y, -1)]), row::Range::Equal(4)),
        Err(builder::Error::UnreachableRange {
            range: row::Range::Equal(4),
            activity_lower: -1,
            activity_upper: 3,
        })
    );
    assert_eq!(
        builder.row(fixture::terms([(x, 2), (y, -1)]), row::Range::AtMost(-2)),
        Err(builder::Error::UnreachableRange {
            range: row::Range::AtMost(-2),
            activity_lower: -1,
            activity_upper: 3,
        })
    );
    assert_eq!(
        builder.row(fixture::terms([(x, 2), (y, -1)]), row::Range::Equal(3)),
        Ok(row::Id::new(0))
    );
}

#[test]
fn objective_not_representable() {
    let mut builder = builder::Builder::new();
    let x = builder.column(fixture::bounds(0, BOUND)).unwrap();
    let y = builder.column(fixture::bounds(0, 1)).unwrap();

    let rejected = builder
        .objective(fixture::terms([(y, 1), (x, 2)]))
        .unwrap_err();
    assert_eq!(
        rejected.error(),
        builder::Error::ObjectiveNotRepresentable {
            objective: objective::Id::new(0),
        }
    );
    let (mut builder, first) = rejected
        .into_builder()
        .objective(fixture::terms([(x, 1)]))
        .unwrap();
    assert_eq!(first, objective::Id::new(0));
    assert_eq!(
        builder.objective(fixture::terms([(x, -1), (y, -1)])),
        Err(builder::Error::ObjectiveNotRepresentable {
            objective: objective::Id::new(1),
        })
    );
}

#[test]
fn lp_objective_admits_wide_activity_and_rejects_second_level() {
    let mut builder = builder::Builder::new();
    let x = builder.column(fixture::bounds(0, BOUND)).unwrap();
    let y = builder.column(fixture::bounds(0, 1)).unwrap();

    let (mut builder, first) = builder
        .lp_objective(fixture::terms([(y, 1), (x, 2)]))
        .unwrap();
    assert_eq!(first, objective::Id::new(0));
    assert_eq!(
        builder.objective(fixture::terms([(y, 1)])),
        Err(builder::Error::ObjectiveNotRepresentable {
            objective: objective::Id::new(1),
        })
    );
    let model = builder.build();
    assert_eq!(model.objectives(), 1);
}

#[test]
fn a_rejected_first_objective_hands_back_the_builder_unchanged() {
    let mut builder = builder::Builder::new();
    let x = builder.column(fixture::bounds(0, BOUND)).unwrap();
    builder
        .row(fixture::terms([(x, 1)]), row::Range::AtMost(1))
        .unwrap();
    let before = format!("{builder:?}");

    let rejected = builder.objective(fixture::terms([(x, 4)])).unwrap_err();

    assert_eq!(format!("{:?}", rejected.into_builder()), before);
}

#[test]
fn too_many_columns() {
    let mut builder = builder::Builder::limited(builder::Limits {
        columns: 2,
        ..builder::Limits::STANDARD
    });

    assert!(builder.column(fixture::bounds(0, 1)).is_ok());
    assert!(builder.column(fixture::bounds(0, 1)).is_ok());
    assert_eq!(
        builder.column(fixture::bounds(0, 1)),
        Err(builder::Error::TooMany {
            quantity: builder::Quantity::Columns,
        })
    );
}

#[test]
fn too_many_rows() {
    let mut builder = builder::Builder::limited(builder::Limits {
        rows: 1,
        ..builder::Limits::STANDARD
    });
    let x = builder.column(fixture::bounds(0, 1)).unwrap();

    assert!(
        builder
            .row(fixture::terms([(x, 1)]), row::Range::AtMost(1))
            .is_ok()
    );
    assert_eq!(
        builder.row(fixture::terms([(x, 1)]), row::Range::AtMost(1)),
        Err(builder::Error::TooMany {
            quantity: builder::Quantity::Rows,
        })
    );
}

#[test]
fn too_many_objectives() {
    let mut builder = builder::Builder::new();
    let x = builder.column(fixture::bounds(0, 1)).unwrap();
    let (mut builder, _) = builder.objective(fixture::terms([(x, 1)])).unwrap();

    for cost in 2..=256 {
        assert!(builder.objective(fixture::terms([(x, cost)])).is_ok());
    }
    assert_eq!(
        builder.objective(fixture::terms([(x, 1)])),
        Err(builder::Error::TooMany {
            quantity: builder::Quantity::Objectives,
        })
    );
}

#[test]
fn too_many_nonzeros() {
    let mut builder = builder::Builder::limited(builder::Limits {
        nonzeros: 3,
        ..builder::Limits::STANDARD
    });
    let x = builder.column(fixture::bounds(0, 1)).unwrap();
    let y = builder.column(fixture::bounds(0, 1)).unwrap();

    assert!(
        builder
            .row(fixture::terms([(x, 1), (y, 1)]), row::Range::AtMost(1))
            .is_ok()
    );
    assert_eq!(
        builder.row(fixture::terms([(x, 1), (y, 1)]), row::Range::AtMost(1)),
        Err(builder::Error::TooMany {
            quantity: builder::Quantity::Nonzeros,
        })
    );
    assert!(
        builder
            .row(fixture::terms([(y, 1)]), row::Range::AtMost(1))
            .is_ok()
    );
}

#[test]
fn too_many_nonzeros_in_a_column() {
    let mut builder = builder::Builder::limited(builder::Limits {
        column_nonzeros: 1,
        ..builder::Limits::STANDARD
    });
    let x = builder.column(fixture::bounds(0, 1)).unwrap();
    let y = builder.column(fixture::bounds(0, 1)).unwrap();

    assert!(
        builder
            .row(fixture::terms([(x, 1)]), row::Range::AtMost(1))
            .is_ok()
    );
    assert_eq!(
        builder.row(fixture::terms([(y, 1), (x, 1)]), row::Range::AtMost(1)),
        Err(builder::Error::TooMany {
            quantity: builder::Quantity::Nonzeros,
        })
    );
    assert!(
        builder
            .row(fixture::terms([(y, 1)]), row::Range::AtMost(1))
            .is_ok()
    );
}

#[test]
fn a_failed_row_changes_nothing() {
    let mut builder = builder::Builder::limited(builder::Limits {
        column_nonzeros: 1,
        ..builder::Limits::STANDARD
    });
    let x = builder.column(fixture::bounds(0, 1)).unwrap();

    assert!(
        builder
            .row(fixture::terms([(x, 1)]), row::Range::AtLeast(2))
            .is_err()
    );
    assert!(
        builder
            .row(fixture::terms([(x, 1)]), row::Range::AtMost(1))
            .is_ok()
    );
    assert_eq!(builder.row_count(), 1);
}

#[test]
fn one_sided_rows_clip_to_the_activity_range() {
    let mut builder = builder::Builder::new();
    let x = builder.column(fixture::bounds(0, 3)).unwrap();
    let y = builder.column(fixture::bounds(-2, 5)).unwrap();
    let line = fixture::terms([(x, 2), (y, -3)]);

    let at_least = builder.row(line.clone(), row::Range::AtLeast(-4)).unwrap();
    let at_most = builder.row(line.clone(), row::Range::AtMost(1)).unwrap();
    let wide = builder
        .row(line.clone(), fixture::between(-100, 100))
        .unwrap();
    let equal = builder.row(line, row::Range::Equal(0)).unwrap();
    let (builder, _) = builder.objective(fixture::terms([(x, 1)])).unwrap();
    let model = builder.build();

    let range = |row: row::Id| {
        model
            .rows
            .get(slot::Row::from(row))
            .map(|range| (range.lower(), range.upper()))
    };
    assert_eq!(range(at_least), Some((-4, 12)));
    assert_eq!(range(at_most), Some((-15, 1)));
    assert_eq!(range(wide), Some((-15, 12)));
    assert_eq!(range(equal), Some((0, 0)));
}

#[test]
fn rows_and_columns_agree() {
    let mut builder = builder::Builder::new();
    let columns: Vec<column::Id> = (0..4)
        .map(|_| builder.column(fixture::bounds(0, 4)).unwrap())
        .collect();
    let [a, b, c, d] = columns.as_slice() else {
        panic!("four columns");
    };
    builder
        .row(fixture::terms([(*c, 3), (*a, 1)]), row::Range::AtMost(9))
        .unwrap();
    builder
        .row(
            fixture::terms([(*b, -2), (*d, 5), (*a, 7)]),
            row::Range::AtLeast(1),
        )
        .unwrap();
    builder
        .row(fixture::terms([]), row::Range::Equal(0))
        .unwrap();
    let (builder, _) = builder
        .objective(fixture::terms([(*d, 1), (*b, 2)]))
        .unwrap();
    let model = builder.build();

    let by_row: Vec<Vec<(u32, i64)>> = (0..model.rows())
        .map(|row| {
            model
                .by_row()
                .line(row)
                .unwrap()
                .map(|(var, value)| (u32::try_from(var.slot()).unwrap(), value))
                .collect()
        })
        .collect();
    assert_eq!(
        by_row,
        vec![vec![(0, 1), (2, 3)], vec![(0, 7), (1, -2), (3, 5)], vec![]]
    );

    let by_column: Vec<Vec<(u32, i64)>> = (0..model.columns())
        .map(|column| {
            model
                .by_column()
                .line(column)
                .unwrap()
                .map(|(row, value)| (u32::try_from(row.slot()).unwrap(), value))
                .collect()
        })
        .collect();
    assert_eq!(
        by_column,
        vec![
            vec![(0, 1), (1, 7)],
            vec![(1, -2)],
            vec![(0, 3)],
            vec![(1, 5)]
        ]
    );
    assert_eq!(model.by_row().nonzeros(), 5);
    assert_eq!(model.by_column().count(), 4);
    assert_eq!(
        model.objective(objective::Id::new(0)),
        Some([(slot::Var::from(*b), 2), (slot::Var::from(*d), 1)].as_slice())
    );
    assert_eq!(
        (model.columns(), model.rows(), model.objectives()),
        (4, 3, 1)
    );
}

#[test]
fn objectives_from_a_list_build_in_order() {
    let mut builder = builder::Builder::new();
    let x = builder.column(fixture::bounds(0, 1)).unwrap();
    let y = builder.column(fixture::bounds(0, 1)).unwrap();

    let (builder, ids) = builder
        .objectives([fixture::terms([(x, 1)]), fixture::terms([(y, -2)])])
        .unwrap();
    let model = builder.build();

    assert_eq!(ids, vec![objective::Id::new(0), objective::Id::new(1)]);
    assert_eq!(
        model.objective(objective::Id::new(1)),
        Some([(slot::Var::from(y), -2)].as_slice())
    );
}

#[test]
fn a_rejected_objective_list_hands_back_the_builder_unchanged() {
    let mut builder = builder::Builder::new();
    let x = builder.column(fixture::bounds(0, BOUND)).unwrap();
    let before = format!("{builder:?}");

    let empty = builder.objectives([]).unwrap_err();
    assert_eq!(empty.error(), builder::Error::NoObjective);
    let builder = empty.into_builder();
    assert_eq!(format!("{builder:?}"), before);

    let refused = builder
        .objectives([fixture::terms([(x, 1)]), fixture::terms([(x, 4)])])
        .unwrap_err();
    assert_eq!(
        refused.error(),
        builder::Error::ObjectiveNotRepresentable {
            objective: objective::Id::new(1),
        }
    );
    assert_eq!(format!("{:?}", refused.into_builder()), before);
}

#[test]
fn a_rejection_formats_without_its_builder() {
    let mut builder = builder::Builder::new();
    let x = builder.column(fixture::bounds(0, BOUND)).unwrap();

    let rejected = builder.objective(fixture::terms([(x, 4)])).unwrap_err();

    assert_eq!(
        format!("{rejected:?}"),
        format!(
            "Rejected {{ error: {:?}, .. }}",
            builder::Error::ObjectiveNotRepresentable {
                objective: objective::Id::new(0),
            }
        )
    );
}

#[test]
fn a_lineage_held_before_an_append_keeps_its_rows_and_the_model_extends_it() {
    let mut current = model::Lineage::fresh();
    current.extend();
    let held = current.clone();
    current.extend();

    assert_eq!(held.cuts.len(), 1);
    assert_eq!(current.cuts.len(), 2);
    assert_eq!(current.relation(&held), model::Relation::Extends);
    assert_eq!(held.relation(&current), model::Relation::Precedes);
    assert_eq!(held.relation(&held.clone()), model::Relation::Extends);
}

#[test]
fn equality_and_the_printed_form_read_the_identities_not_the_buffer() {
    let build = slot::Identity::fresh();
    let cuts = vec![slot::Identity::fresh(), slot::Identity::fresh()];
    let shared = model::Lineage {
        build,
        cuts: sync::Arc::new(cuts.clone()),
    };
    let apart = model::Lineage {
        build,
        cuts: sync::Arc::new(cuts.clone()),
    };

    assert_eq!(shared, apart);
    assert_eq!(
        format!("{shared:?}"),
        format!("Lineage {{ build: {build:?}, cuts: {cuts:?} }}")
    );
}
