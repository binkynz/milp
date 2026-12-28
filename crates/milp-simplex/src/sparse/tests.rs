use proptest::prelude::*;

use super::{Bitmap, Lines, Matrix, Scattered};
use crate::error::Error;
use crate::slot::{Row, Var};

#[test]
fn lines_validate_parts_and_sort_triplets() {
    assert_eq!(
        Lines::<Var, i64>::from_parts(vec![], vec![], vec![]).unwrap_err(),
        Error::DimensionMismatch
    );
    assert_eq!(
        Lines::from_parts(vec![0, 2], vec![Var::new(0)], vec![1]).unwrap_err(),
        Error::DimensionMismatch
    );
    assert_eq!(
        Lines::from_parts(vec![0, 2, 1], vec![Var::new(0), Var::new(1)], vec![1, 2]).unwrap_err(),
        Error::DimensionMismatch
    );

    let entries = vec![
        (Row::new(1), Var::new(2), 5_i64),
        (Row::new(0), Var::new(1), 3_i64),
        (Row::new(1), Var::new(0), -2_i64),
    ];
    let lines = Lines::from_triplets(2, &entries).expect("valid triplets");
    assert_eq!(lines.line_count(), 2);
    assert_eq!(lines.nnz(), 3);
    assert_eq!(lines.max_line_len(), 2);
    assert_eq!(lines.line(0), Some((&[Var::new(1)][..], &[3][..])));
    assert_eq!(
        lines.line(1),
        Some((&[Var::new(0), Var::new(2)][..], &[-2, 5][..]))
    );
    assert_eq!(lines.line(2), None);

    let dup = vec![
        (Row::new(0), Var::new(1), 2_i64),
        (Row::new(0), Var::new(1), 4_i64),
    ];
    assert_eq!(
        Lines::from_triplets(1, &dup).unwrap_err(),
        Error::DuplicateEntry
    );
}

#[test]
fn matrix_csc_and_csr_stay_synchronized() {
    let entries = vec![
        (Row::new(0), Var::new(0), 1_i64),
        (Row::new(0), Var::new(2), 4_i64),
        (Row::new(1), Var::new(0), -3_i64),
        (Row::new(2), Var::new(1), 7_i64),
    ];
    let matrix = Matrix::from_triplets(3, 3, &entries).expect("valid matrix");
    assert_eq!(matrix.row_count(), 3);
    assert_eq!(matrix.var_count(), 3);
    assert_eq!(matrix.nnz(), 4);
    assert_eq!(
        matrix.col(Var::new(0)),
        Some((&[Row::new(0), Row::new(1)][..], &[1, -3][..]))
    );
    assert_eq!(
        matrix.col(Var::new(1)),
        Some((&[Row::new(2)][..], &[7][..]))
    );
    assert_eq!(
        matrix.row(Row::new(0)),
        Some((&[Var::new(0), Var::new(2)][..], &[1, 4][..]))
    );
    assert_eq!(matrix.col_len(Var::new(2)), 1);
    assert_eq!(matrix.row_len(Row::new(2)), 1);
}

#[test]
fn bitmap_iterates_across_word_boundaries() {
    let mut map = Bitmap::new(130);
    assert!(map.is_all_zero());
    assert!(map.set(0));
    assert!(!map.set(0));
    assert!(map.set(63));
    assert!(map.set(64));
    assert!(map.set(129));
    assert!(!map.set(130));
    assert_eq!(map.count_ones(), 4);
    let ones: Vec<usize> = map.iter_ones().collect();
    assert_eq!(ones, vec![0, 63, 64, 129]);

    map.resize(64);
    assert_eq!(map.iter_ones().collect::<Vec<_>>(), vec![0, 63]);
    assert!(map.clear_bit(63));
    assert!(!map.contains(63));
    map.clear_all();
    assert!(map.is_all_zero());
}

#[test]
fn scattered_accumulates_tidies_and_drains_sorted() {
    let mut acc: Scattered<Row> = Scattered::new(5);
    assert!(acc.is_empty());
    acc.add(Row::new(3), 2.5).expect("in range");
    acc.add(Row::new(1), 1e-13).expect("in range");
    acc.add(Row::new(3), -0.5).expect("accumulate");
    acc.set(Row::new(0), -4.0).expect("set");
    assert_eq!(acc.add(Row::new(5), 1.0), Err(Error::DimensionMismatch));
    assert_eq!(acc.nnz(), 3);

    let mut out = Vec::new();
    acc.drain_sorted(1e-12, &mut out);
    assert_eq!(out, vec![(Row::new(0), -4.0), (Row::new(3), 2.0)]);
    assert!(acc.is_empty());
    assert_eq!(
        acc.get(Row::new(3)).total_cmp(&0.0),
        std::cmp::Ordering::Equal
    );
}

proptest! {
    #[test]
    fn bitmap_matches_btreeset_model(ops in prop::collection::vec((0_usize..200, any::<bool>()), 0..64)) {
        let mut bitmap = Bitmap::new(200);
        let mut expected = std::collections::BTreeSet::new();
        for (idx, set) in ops {
            if set {
                assert_eq!(bitmap.set(idx), expected.insert(idx));
            } else {
                assert_eq!(bitmap.clear_bit(idx), expected.remove(&idx));
            }
        }
        let actual: Vec<usize> = bitmap.iter_ones().collect();
        let wanted: Vec<usize> = expected.into_iter().collect();
        prop_assert_eq!(actual, wanted);
    }
}
