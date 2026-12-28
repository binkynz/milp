//! Unit tests for row provenance.

use super::{CutFamily, RowRef, StampedPoolRef};
use crate::coord::{CutId, FamilyId, NodeId, OrigRow};

fn every_variant() -> [RowRef; 6] {
    [
        RowRef::Original(OrigRow::new(3)),
        RowRef::Cut {
            id: CutId::new(7),
            family: CutFamily::Mir,
        },
        RowRef::Pool(StampedPoolRef {
            cut: CutId::new(8),
            stamp: 2,
        }),
        RowRef::Branch {
            node: NodeId::new(5),
        },
        RowRef::Lazy {
            family: FamilyId::new(1),
            id: CutId::new(9),
        },
        RowRef::Auxiliary,
    ]
}

#[test]
fn only_original_rows_expose_an_original_index() {
    let rows = every_variant().map(|row| row.as_orig_row());
    assert_eq!(rows, [Some(OrigRow::new(3)), None, None, None, None, None]);
    assert_eq!(
        every_variant().map(|row| row.is_original()),
        [true, false, false, false, false, false]
    );
}

#[test]
fn cut_identity_covers_direct_pooled_and_lazy_cuts() {
    let ids = every_variant().map(|row| row.cut_id().map(CutId::get));
    assert_eq!(ids, [None, Some(7), Some(8), None, Some(9), None]);
    assert_eq!(
        every_variant().map(|row| row.is_cut()),
        [false, true, true, false, true, false]
    );
}

#[test]
fn display_names_the_source_and_its_identifiers() {
    assert_eq!(
        every_variant().map(|row| row.to_string()),
        [
            "orow#3",
            "mir cut#7",
            "pool cut#8@2",
            "branch node#5",
            "lazy fam#1 cut#9",
            "auxiliary",
        ]
    );
    assert_eq!(CutFamily::Other(FamilyId::new(4)).to_string(), "fam#4");
}

#[test]
fn a_reused_pool_slot_differs_by_stamp() {
    let old = StampedPoolRef {
        cut: CutId::new(1),
        stamp: 1,
    };
    let new = StampedPoolRef { stamp: 2, ..old };
    assert_ne!(old, new);
    assert!(old < new);
}
