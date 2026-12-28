use milp_core::index::{IndexVec, Key};

use super::{Col, Position, Row, Var, checked_len, key_from_usize};
use crate::error::Error;

#[test]
fn typed_keys_round_trip_with_index_vec() {
    let mut vars: IndexVec<Var, i64> = IndexVec::new();
    let v0 = vars.push(10).expect("push v0");
    let v1 = vars.push(20).expect("push v1");
    assert_eq!(v0, Var::new(0));
    assert_eq!(v1, Var::new(1));
    assert_eq!(vars.get(v0), Some(&10));
    assert_eq!(vars.get(v1), Some(&20));

    let collected: Vec<(Var, i64)> = vars.iter().map(|(k, &v)| (k, v)).collect();
    assert_eq!(collected, vec![(Var::new(0), 10), (Var::new(1), 20)]);

    let r = Row::from_index(3);
    let p = Position::from_index(4);
    let c = Col::from_index(5);
    assert_eq!((r.index(), p.index(), c.index()), (3, 4, 5));
}

#[test]
fn checked_len_and_key_conversion_boundaries() {
    assert_eq!(checked_len("test", 0), Ok(0));
    assert_eq!(checked_len("test", 42), Ok(42));
    assert_eq!(key_from_usize::<Row>("row", 7), Ok(Row::new(7)));

    if usize::BITS > 32 {
        let too_big = usize::try_from(u64::from(u32::MAX) + 1).expect("fits on 64-bit");
        assert_eq!(
            checked_len("table", too_big),
            Err(Error::CapacityExceeded {
                kind: "table",
                count: too_big,
                max: u32::MAX,
            })
        );
        assert!(matches!(
            key_from_usize::<Var>("var", too_big),
            Err(Error::CapacityExceeded { kind: "var", .. })
        ));
    }
}
