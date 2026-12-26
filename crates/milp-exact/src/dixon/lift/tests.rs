use num_traits::{Signed as _, Zero as _};

/// Cyclic bidiagonal system with near-`2^62` pivots, so `det(B)` and the solutions span about
/// `62 n` bits and lifting runs past the coarse checkpoint stride.
fn cyclic_rows(n: usize) -> Vec<Vec<(u32, i64)>> {
    (0..n)
        .map(|r| {
            let col = u32::try_from(r).unwrap_or(u32::MAX);
            let next = u32::try_from((r + 1) % n).unwrap_or(u32::MAX);
            let pivot = (1_i64 << 62) - 57 - 2 * i64::try_from(r).unwrap_or(0);
            let off = match r % 4 {
                0 => 1,
                1 => -1,
                2 => 3 + i64::try_from(r).unwrap_or(0),
                _ => -(1_i64 << 40),
            };
            vec![(col, pivot), (next, off)]
        })
        .collect()
}

#[test]
fn deep_lift_pair_is_exact_across_coarse_checkpoints() {
    let n = 300_usize;
    let rows = cyclic_rows(n);
    let rhs: Vec<num_bigint::BigInt> = (0..n)
        .map(|r| num_bigint::BigInt::from(i64::try_from(r % 7).unwrap_or(0) - 3))
        .collect();
    let dual_rhs: Vec<num_bigint::BigInt> = (0..n)
        .map(|r| num_bigint::BigInt::from(if r % 3 == 0 { -(1_i64 << 50) } else { 1 }))
        .collect();
    let ((pn, pd), (dn, dd)) =
        super::super::solve_pair_i64_scaled_with(n, &rows, &rhs, &dual_rhs, None)
            .expect("nonsingular cyclic system");
    // Denominators near `det(B)` need more than 512 digits of `2^61` for both halves, so the
    // reconstruction only succeeds above the coarse-stride threshold.
    assert!(pd.bits() > 15_700, "primal denominator bits {}", pd.bits());
    assert!(super::verify_common_den_i64(&rows, &rhs, &pn, &pd));
    let mut transpose: Vec<Vec<(u32, i64)>> = vec![Vec::new(); n];
    for (r, row) in rows.iter().enumerate() {
        for &(c, v) in row {
            if let Some(t) = transpose.get_mut(c as usize) {
                t.push((u32::try_from(r).unwrap_or(u32::MAX), v));
            }
        }
    }
    assert!(super::verify_common_den_i64(
        &transpose, &dual_rhs, &dn, &dd
    ));
    let (sn, sd) =
        super::super::solve_i64_scaled_with(n, &rows, &rhs, None).expect("primal-only solve");
    for (x, y) in pn.iter().zip(&sn) {
        assert_eq!(x * &sd, y * &pd);
    }
    assert!(pd.is_positive() && !pn.iter().all(num_bigint::BigInt::is_zero));
}
