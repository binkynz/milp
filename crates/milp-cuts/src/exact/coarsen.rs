//! Proof-scaling rules applied when GCD reduction or power-of-two coarsening transforms a cut.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::{self, column};
use milp_core::space::validity;
use milp_exact::number;
use milp_model::kernel::cut_proof as pf;
use milp_model::policy;

use super::BoundSides;

pub(super) fn update_proof_for_coarsening(
    proof: &pf::CutProof,
    div: i128,
    rounded_step: bool,
    all_scaled_int: bool,
    extra_rows: &[(pf::RowPremise, i128)],
    extra_cols: &[(pf::ColumnPremise, i128)],
    certified: policy::CertifiedMode,
) -> Option<pf::CutProof> {
    let is_vipr = matches!(certified, policy::CertifiedMode::Vipr);
    if matches!(proof.evidence, pf::ProofEvidence::Uncertified) {
        return if is_vipr { None } else { Some(proof.clone()) };
    }
    if div == 1 && extra_rows.is_empty() && extra_cols.is_empty() {
        return Some(proof.clone());
    }
    let mut updated = proof.clone();
    if let pf::ProofEvidence::Combined(ref mut comb) = updated.evidence {
        let fresh = comb.divisor == 1 && comb.round == pf::RoundMode::Exact;
        let existing = extra_rows.is_empty()
            && extra_cols.is_empty()
            && (comb.round == pf::RoundMode::IntegerRounded || !rounded_step);
        if (fresh || existing) && (all_scaled_int || div == 1) {
            comb.rows.extend(extra_rows.iter().copied());
            comb.columns.extend(extra_cols.iter().copied());
            comb.divisor = comb.divisor.checked_mul(div)?;
            if rounded_step {
                comb.round = pf::RoundMode::IntegerRounded;
            }
            return Some(updated);
        }
    }
    if let pf::ProofEvidence::Split(ref mut split) = updated.evidence
        && extra_rows.is_empty()
        && extra_cols.is_empty()
        && !rounded_step
        && (all_scaled_int || div == 1)
    {
        for arm in &mut split.arms {
            arm.divisor = arm.divisor.checked_mul(div)?;
        }
        return Some(updated);
    }
    if is_vipr {
        return None;
    }
    let round = if rounded_step {
        pf::RoundMode::IntegerRounded
    } else {
        pf::RoundMode::Exact
    };
    updated.evidence = pf::ProofEvidence::Relaxed(Box::new(pf::RelaxedProof::new(
        Box::new(updated.evidence),
        div,
        extra_rows.to_vec(),
        extra_cols.to_vec(),
        round,
    )));

    Some(updated)
}

fn col_bound_for_scope(
    col: &column::Column,
    sides: Option<&BoundSides>,
    is_global: bool,
    side: domain::Side,
) -> Option<i64> {
    if is_global {
        let col_side = match side {
            domain::Side::Upper => col.upper(),
            domain::Side::Lower => col.lower(),
        };
        match col_side {
            column::Side::Finite(v) => Some(v),
            column::Side::Free => None,
        }
    } else {
        match side {
            domain::Side::Upper => sides.and_then(|s| s.exact_upper()),
            domain::Side::Lower => sides.and_then(|s| s.exact_lower()),
        }
    }
}

/// Checks whether a [`pf::CombinedProof`] exactly derives `terms <= upper` under the same
/// linear/Chvátal-Gomory rule enforced by the VIPR proof generator.
pub(crate) fn is_combined_proof_certifiable(
    problem: &problem::Problem,
    bound_sides: &[BoundSides],
    proof_validity: validity::Validity,
    terms: &[(column::Id, i128)],
    upper: i128,
    comb: &pf::CombinedProof,
) -> bool {
    if comb.divisor <= 0 || terms.is_empty() {
        return false;
    }
    let is_global = proof_validity.region() == validity::Region::Global;
    let Ok(div_rat) = number::Rational::new(comb.divisor, 1) else {
        return false;
    };

    let mut base_terms: BTreeMap<usize, number::Rational> = BTreeMap::new();
    let mut base_rhs = number::Rational::zero();

    for &(rp, weight) in &comb.rows {
        if weight == 0 {
            continue;
        }
        if weight < 0 {
            return false;
        }
        let (cid, side, row_div) = match rp {
            pf::RowPremise::Problem {
                constraint,
                side,
                divisor,
                ..
            } => (constraint, side, divisor),
            pf::RowPremise::Cut { .. } => return false,
        };
        if row_div <= 0 {
            return false;
        }
        let Some(con) = problem.constraints().get(cid) else {
            return false;
        };
        let Some(lin) = con.as_linear() else {
            return false;
        };
        let (lo, hi) = lin.range().bounds();
        let Some(axiom_rhs_i64) = (match side {
            domain::Side::Upper => hi,
            domain::Side::Lower => lo,
        }) else {
            return false;
        };
        let Ok(raw_mult) = number::Rational::new(weight, i128::from(row_div)) else {
            return false;
        };
        let signed = match side {
            domain::Side::Upper => raw_mult,
            domain::Side::Lower => raw_mult.negated(),
        };
        let Ok(axiom_rhs) = number::Rational::new(i128::from(axiom_rhs_i64), 1) else {
            return false;
        };
        base_rhs = &base_rhs + &(&signed * &axiom_rhs);
        for &(col, coeff) in lin.terms() {
            if coeff == 0 {
                continue;
            }
            let Ok(c_rat) = number::Rational::new(i128::from(coeff), 1) else {
                return false;
            };
            let prod = &signed * &c_rat;
            let entry = base_terms
                .entry(col.slot())
                .or_insert_with(number::Rational::zero);
            *entry = &*entry + &prod;
        }
    }

    let mut target_by_col: BTreeMap<usize, number::Rational> = BTreeMap::new();
    let mut all_int = true;
    for &(col, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let Some(col_info) = problem.columns().get(col) else {
            return false;
        };
        if col_info.integrality() != column::Integrality::Integer {
            all_int = false;
        }
        let Ok(c_rat) = number::Rational::new(coeff, 1) else {
            return false;
        };
        let entry = target_by_col
            .entry(col.slot())
            .or_insert_with(number::Rational::zero);
        *entry = &*entry + &c_rat;
    }

    let Some(mut rhs_acc) = base_rhs.checked_div(&div_rat) else {
        return false;
    };
    // `comb.columns` is intentionally ignored because missing column deltas are derived from active bounds.
    let mut base_it = base_terms.iter().peekable();
    let mut targ_it = target_by_col.iter().peekable();
    loop {
        let (col_slot, base_c, targ_c) = match (base_it.peek(), targ_it.peek()) {
            (Some(&(bk, _)), Some(&(tk, _))) => match bk.cmp(tk) {
                Ordering::Less => {
                    let Some((&col, bv)) = base_it.next() else {
                        break;
                    };
                    (col, Some(bv), None)
                }
                Ordering::Greater => {
                    let Some((&col, tv)) = targ_it.next() else {
                        break;
                    };
                    (col, None, Some(tv))
                }
                Ordering::Equal => {
                    let (Some((&col, bv)), Some((_, tv))) = (base_it.next(), targ_it.next()) else {
                        break;
                    };
                    (col, Some(bv), Some(tv))
                }
            },
            (Some(_), None) => {
                let Some((&col, bv)) = base_it.next() else {
                    break;
                };
                (col, Some(bv), None)
            }
            (None, Some(_)) => {
                let Some((&col, tv)) = targ_it.next() else {
                    break;
                };
                (col, None, Some(tv))
            }
            (None, None) => break,
        };
        let scaled_delta = match (targ_c, base_c) {
            (Some(tv), Some(bv)) => &(tv * &div_rat) - bv,
            (Some(tv), None) => tv * &div_rat,
            (None, Some(bv)) => bv.negated(),
            (None, None) => continue,
        };
        if scaled_delta.is_zero() {
            continue;
        }
        let Some(mult) = scaled_delta.checked_div(&div_rat) else {
            return false;
        };
        let Ok(slot_u32) = u32::try_from(col_slot) else {
            return false;
        };
        let col_id = column::Id::new(slot_u32);
        let Some(col_info) = problem.columns().get(col_id) else {
            return false;
        };
        let side = if mult.is_positive() {
            domain::Side::Upper
        } else {
            domain::Side::Lower
        };
        let Some(b_val_i64) =
            col_bound_for_scope(col_info, bound_sides.get(col_slot), is_global, side)
        else {
            return false;
        };
        let Ok(b_val) = number::Rational::new(i128::from(b_val_i64), 1) else {
            return false;
        };
        rhs_acc = &rhs_acc + &(&mult * &b_val);
    }

    let Ok(upper_rat) = number::Rational::new(upper, 1) else {
        return false;
    };
    if comb.round == pf::RoundMode::IntegerRounded || comb.divisor > 1 {
        if !all_int {
            return false;
        }
        // For integer `upper`, `floor(rhs_acc) <= upper` iff `rhs_acc < upper + 1`.
        let Some(next_upper) = upper.checked_add(1) else {
            return false;
        };
        let Ok(next_rat) = number::Rational::new(next_upper, 1) else {
            return false;
        };
        rhs_acc < next_rat
    } else {
        rhs_acc <= upper_rat
    }
}

/// Checks `comb` as given, and when all cut variables are integer also searches a bounded set of
/// candidate positive divisors derived from single-row premises to find an exact VIPR-certifiable
/// linear or Chvátal-Gomory [`pf::CombinedProof`].
pub(crate) fn certifiable_combined_proof(
    problem: &problem::Problem,
    bound_sides: &[BoundSides],
    proof_validity: validity::Validity,
    terms: &[(column::Id, i128)],
    upper: i128,
    comb: &pf::CombinedProof,
) -> Option<pf::CombinedProof> {
    if is_combined_proof_certifiable(problem, bound_sides, proof_validity, terms, upper, comb) {
        return Some(comb.clone());
    }

    let all_int = terms.iter().all(|&(col, c)| {
        c == 0
            || problem
                .columns()
                .get(col)
                .is_some_and(|info| info.integrality() == column::Integrality::Integer)
    });
    if !all_int || comb.rows.is_empty() {
        return None;
    }

    let mut candidates: Vec<i128> = Vec::with_capacity(8);
    let push_unique = |list: &mut Vec<i128>, d: i128| {
        if d > 0 && list.len() < 10 && !list.contains(&d) {
            list.push(d);
        }
    };
    push_unique(&mut candidates, 1);
    if let [
        (
            pf::RowPremise::Problem {
                constraint,
                divisor: row_div,
                ..
            },
            1,
        ),
    ] = comb.rows.as_slice()
        && *row_div == 1
        && let Some(lin) = problem
            .constraints()
            .get(*constraint)
            .and_then(|c| c.as_linear())
    {
        let mut mags: Vec<i128> = lin
            .terms()
            .iter()
            .filter_map(|&(_, c)| {
                let m = i128::from(c).checked_abs()?;
                (m > 0).then_some(m)
            })
            .collect();
        mags.sort_unstable();
        mags.dedup();
        if let Some(&min_m) = mags.first() {
            push_unique(&mut candidates, min_m);
        }
        for &m in mags.iter().take(6) {
            push_unique(&mut candidates, m);
        }
        if let Some(&max_m) = mags.last() {
            push_unique(&mut candidates, max_m);
        }
    }

    for div in candidates {
        let trial = pf::CombinedProof::new(
            comb.rows.clone(),
            comb.columns.clone(),
            div,
            pf::RoundMode::IntegerRounded,
        );
        if is_combined_proof_certifiable(problem, bound_sides, proof_validity, terms, upper, &trial)
        {
            return Some(trial);
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{builder, constraint, objective};
    use milp_core::space::{node, validity};
    use milp_model::kernel::cut_proof as pf;
    use milp_model::policy;

    use crate::exact;

    #[test]
    fn update_proof_for_coarsening_rejects_uncertified_noop_in_vipr_mode() {
        let proof = pf::CutProof::uncertified(validity::Validity::below(node::NodeId::new(0, 0)));
        assert!(
            super::update_proof_for_coarsening(
                &proof,
                1,
                false,
                true,
                &[],
                &[],
                policy::CertifiedMode::Vipr,
            )
            .is_none()
        );
        for mode in [policy::CertifiedMode::Off, policy::CertifiedMode::Checked] {
            let kept = super::update_proof_for_coarsening(&proof, 1, false, true, &[], &[], mode)
                .expect("non-VIPR mode preserves uncertified proof");
            assert!(matches!(kept.evidence, pf::ProofEvidence::Uncertified));
        }
    }

    #[test]
    fn certifiable_combined_proof_finds_cg_divisor_and_rejects_invalid_exact_claim() {
        // 3 x0 - 5 x1 + 2 x2 + 2 x3 == 5, x in {0, 1}
        // Cut -x0 + x1 <= -1 is NOT derivable with divisor=1, IS derivable with divisor=3.
        let mut b = builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let x3 = b.add_binary().expect("x3");
        let r0 = b
            .add_linear_domain(
                vec![(x0, 3), (x1, -5), (x2, 2), (x3, 2)],
                domain::Range::Equal(5),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Minimize,
            [(x0, 1)],
            0,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let sides = exact::read_col_bound_sides(&prob);
        let claimed = pf::CombinedProof::new(
            vec![(pf::RowPremise::problem(r0, domain::Side::Lower, 1, 5), 1)],
            Vec::new(),
            1,
            pf::RoundMode::IntegerRounded,
        );
        let terms = [(x0, -1_i128), (x1, 1_i128)];
        assert!(!super::is_combined_proof_certifiable(
            &prob,
            &sides,
            prob.validity(),
            &terms,
            -1,
            &claimed,
        ));
        let fixed =
            super::certifiable_combined_proof(&prob, &sides, prob.validity(), &terms, -1, &claimed)
                .expect("must discover divisor=3 CG proof");
        assert_eq!(fixed.divisor, 3);
        assert_eq!(fixed.round, pf::RoundMode::IntegerRounded);
    }

    #[test]
    fn is_combined_proof_certifiable_merges_target_only_and_empty_base_terms() {
        let mut b = builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let r0 = b
            .add_linear_domain(
                vec![(x0, 1), (x2, 1)],
                domain::Range::AtMost(1),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Minimize,
            [(x0, 1)],
            0,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let sides = exact::read_col_bound_sides(&prob);

        // Empty `base_terms` with target-only columns: derived purely from variable bounds.
        let empty_rows = pf::CombinedProof::new(Vec::new(), Vec::new(), 1, pf::RoundMode::Exact);
        assert!(super::is_combined_proof_certifiable(
            &prob,
            &sides,
            prob.validity(),
            &[(x0, 1), (x1, -1)],
            1,
            &empty_rows,
        ));
        assert!(!super::is_combined_proof_certifiable(
            &prob,
            &sides,
            prob.validity(),
            &[(x0, 1), (x1, -1)],
            0,
            &empty_rows,
        ));
        assert!(!super::is_combined_proof_certifiable(
            &prob,
            &sides,
            prob.validity(),
            &[],
            0,
            &empty_rows,
        ));

        // Overlap (`x0`), base-only (`x2`), and target-only (`x1`) all in one merge.
        let with_row = pf::CombinedProof::new(
            vec![(pf::RowPremise::problem(r0, domain::Side::Upper, 1, 1), 1)],
            Vec::new(),
            1,
            pf::RoundMode::Exact,
        );
        // r0: x0 + x2 <= 1, plus x1 <= 1 and -x2 <= 0 gives x0 + x1 <= 2.
        assert!(super::is_combined_proof_certifiable(
            &prob,
            &sides,
            prob.validity(),
            &[(x0, 1), (x1, 1)],
            2,
            &with_row,
        ));
        assert!(!super::is_combined_proof_certifiable(
            &prob,
            &sides,
            prob.validity(),
            &[(x0, 1), (x1, 1)],
            1,
            &with_row,
        ));
    }
}
