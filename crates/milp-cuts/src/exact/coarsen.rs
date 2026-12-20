//! Proof-scaling rules applied when GCD reduction or power-of-two coarsening transforms a cut.

use milp_model::kernel::cut_proof as pf;
use milp_model::policy;

pub(super) fn update_proof_for_coarsening(
    proof: &pf::CutProof,
    div: i128,
    rounded_step: bool,
    all_scaled_int: bool,
    extra_rows: &[(pf::RowPremise, i128)],
    extra_cols: &[(pf::ColumnPremise, i128)],
    certified: policy::CertifiedMode,
) -> Option<pf::CutProof> {
    if div == 1 && extra_rows.is_empty() && extra_cols.is_empty() {
        return Some(proof.clone());
    }
    let is_vipr = matches!(certified, policy::CertifiedMode::Vipr);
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
