//! Static orbitopal and `Omega`-lex box propagation rules.

use milp_core::clock;

use crate::{factors, orbitope, orbitope_fix};

/// Applies exact `S_k` orbitopal fixing rules on binary column bounds `bounds`.
///
/// Returns `false` if a symmetry conflict renders the subproblem infeasible.
#[must_use]
pub fn tighten_orbitope_boxes(
    spec: &orbitope::OrbitopalSpec,
    bounds: &mut [(i64, i64)],
    fixings: &mut Vec<super::SymmetryFixing>,
    clock: &mut clock::DetClock,
) -> bool {
    let mut changed = true;
    while changed {
        changed = false;
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(spec.rows.saturating_mul(spec.cols)).unwrap_or(u64::MAX),
        );

        if spec.staircase_rows > 0
            && !orbitope_fix::propagate_packing_staircase(spec, bounds, fixings, &mut changed)
        {
            return false;
        }

        if !orbitope_fix::propagate_adjacent_columns_lex(spec, bounds, fixings, &mut changed) {
            return false;
        }
    }

    true
}

/// Applies static `Omega`-lex ordering constraints from one factor onto `bounds`.
#[must_use]
pub fn tighten_lex_boxes(
    lex: &factors::LexFactor,
    bounds: &mut [(i64, i64)],
    fixings: &mut Vec<super::SymmetryFixing>,
    clock: &mut clock::DetClock,
) -> bool {
    let mut changed = true;
    while changed {
        changed = false;
        for perm in &lex.generators {
            clock.record(
                clock::CounterFamily::Propagation,
                u64::try_from(lex.omega.len()).unwrap_or(u64::MAX),
            );
            for &col in &lex.omega {
                let img = perm.image_of(col);
                if img == col {
                    continue;
                }
                let (Some(&(lo_a, hi_a)), Some(&(lo_b, hi_b))) =
                    (bounds.get(col as usize), bounds.get(img as usize))
                else {
                    break;
                };
                if lo_a > hi_a || lo_b > hi_b {
                    return false;
                }
                match lex.tau_sign {
                    factors::OrbitalDirection::Upper => {
                        if hi_a < lo_b {
                            return false;
                        }
                        if lo_b > lo_a
                            && !super::fix_bound(
                                col,
                                lo_b,
                                hi_a,
                                super::FixingOrigin::StaticLex,
                                bounds,
                                fixings,
                                &mut changed,
                            )
                        {
                            return false;
                        }
                        if hi_a < hi_b
                            && !super::fix_bound(
                                img,
                                lo_b,
                                hi_a,
                                super::FixingOrigin::StaticLex,
                                bounds,
                                fixings,
                                &mut changed,
                            )
                        {
                            return false;
                        }
                    }
                    factors::OrbitalDirection::Lower => {
                        if lo_a > hi_b {
                            return false;
                        }
                        if hi_b < hi_a
                            && !super::fix_bound(
                                col,
                                lo_a,
                                hi_b,
                                super::FixingOrigin::StaticLex,
                                bounds,
                                fixings,
                                &mut changed,
                            )
                        {
                            return false;
                        }
                        if lo_a > lo_b
                            && !super::fix_bound(
                                img,
                                lo_a,
                                hi_b,
                                super::FixingOrigin::StaticLex,
                                bounds,
                                fixings,
                                &mut changed,
                            )
                        {
                            return false;
                        }
                    }
                }
                let (Some(&(na, nha)), Some(&(nb, nhb))) =
                    (bounds.get(col as usize), bounds.get(img as usize))
                else {
                    break;
                };
                if na == nha && nb == nhb && na == nb {
                    continue;
                }
                break;
            }
        }
    }

    true
}
