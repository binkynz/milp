use milp_core::index::{IndexVec, Key};

use super::{
    Col, ColumnKind, LpCol, LpRow, Position, ReducedCol, ReducedRow, SubCol, classify_col,
    logical_col, structural_col,
};
use crate::error::{Error, TableKind};

#[test]
fn typed_keys_round_trip_with_index_vec() {
    let mut cols: IndexVec<LpCol, i64> = IndexVec::new();
    let v0 = cols.push(10).expect("push v0");
    let v1 = cols.push(20).expect("push v1");
    assert_eq!(v0, LpCol::new(0));
    assert_eq!(v1, LpCol::new(1));
    assert_eq!(cols.get(v0), Some(&10));
    assert_eq!(cols.get(v1), Some(&20));

    let collected: Vec<(LpCol, i64)> = cols.iter().map(|(k, &v)| (k, v)).collect();
    assert_eq!(collected, vec![(LpCol::new(0), 10), (LpCol::new(1), 20)]);

    let r = LpRow::from_index(3);
    let p = Position::from_index(4);
    let c = Col::from_index(5);
    let rc = ReducedCol::from_index(1);
    let rr = ReducedRow::from_index(2);
    let sc = SubCol::from_index(0);
    assert_eq!(
        (
            r.index(),
            p.index(),
            c.index(),
            rc.index(),
            rr.index(),
            sc.index()
        ),
        (3, 4, 5, 1, 2, 0)
    );
    assert_eq!(structural_col(v1), Col::new(1));
    assert_eq!(logical_col(2, r), Ok(Col::new(5)));
    assert_eq!(
        classify_col(2, 4, Col::new(1)),
        Ok(ColumnKind::Structural(v1))
    );
    assert_eq!(classify_col(2, 4, Col::new(5)), Ok(ColumnKind::Logical(r)));
    assert_eq!(
        classify_col(2, 4, Col::new(6)),
        Err(Error::DimensionMismatch)
    );
}

#[test]
fn checked_len_and_key_conversion_boundaries() {
    assert_eq!(TableKind::IndexTable.checked_len(0), Ok(0));
    assert_eq!(TableKind::IndexTable.checked_len(42), Ok(42));
    assert_eq!(
        TableKind::ModelRows.key_from_usize::<LpRow>(7),
        Ok(LpRow::new(7))
    );

    if usize::BITS > 32 {
        let too_big = usize::try_from(u64::from(u32::MAX) + 1).expect("fits on 64-bit");
        assert_eq!(
            TableKind::IndexTable.checked_len(too_big),
            Err(Error::CapacityExceeded {
                kind: TableKind::IndexTable,
                count: too_big,
                max: u32::MAX,
            })
        );
        assert!(matches!(
            TableKind::ModelVars.key_from_usize::<LpCol>(too_big),
            Err(Error::CapacityExceeded {
                kind: TableKind::ModelVars,
                ..
            })
        ));
    }
}
