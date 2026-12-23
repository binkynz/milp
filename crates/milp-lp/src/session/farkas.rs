//! Infeasibility proofs restated against declared row sides for [`super::ExactLpSession`].

use milp_exact::number;
use milp_simplex::{
    bound as simplex_bound, cert as simplex_cert, model as simplex_model,
    session as simplex_session,
};

use crate::dyadic;
use crate::outcome;
use crate::verify;

impl super::ExactLpSession {
    /// Reports `farkas`, proved on `proved_on`, against declared row sides.
    ///
    /// A multiplier on a bound-implied row side is dropped: the column bounds already imply that
    /// side, so the remaining rows prove at least the same margin.
    pub(super) fn infeasible_solution(
        &self,
        farkas: &simplex_cert::Farkas,
        proved_on: &simplex_session::Session,
        row_ids: &[Option<simplex_model::row::Id>],
    ) -> Result<crate::LpSolution, crate::LpError> {
        let (raw_mults, mut margin) = dyadic::multiplier_to_rational(farkas);
        let proved = raw_mults.len();
        let mut declared = Vec::with_capacity(proved);
        for (srow, mult) in raw_mults {
            let slot = row_ids
                .iter()
                .position(|opt| *opt == Some(srow))
                .ok_or_else(|| broken_proof("names an unknown row"))?;
            let row = self
                .model
                .rows()
                .get(slot)
                .ok_or_else(|| broken_proof("names an unknown row"))?;
            let (Some(range), Some(sides)) = (
                row.range,
                proved_on.bounds(simplex_bound::Target::Row(srow)),
            ) else {
                return Err(broken_proof("names an unbounded row"));
            };
            let sign = sign_of(&mult);
            if !mult.is_zero()
                && verify::is_declared_side(range, (sides.lower(), sides.upper()), sign)
            {
                declared.push((slot, mult));
            }
        }
        declared.sort_by_key(|&(slot, _)| slot);
        if declared.len() != proved {
            margin = self.declared_margin(&declared)?;
        }

        let mut multipliers = Vec::with_capacity(declared.len());
        for (slot, mult) in declared {
            let (Ok(row_u32), Some(row)) = (u32::try_from(slot), self.model.rows().get(slot))
            else {
                return Err(crate::LpError::Overflow);
            };
            multipliers.push((crate::Row::from_slot(row_u32), mult * &row.scale));
        }
        Ok(crate::LpSolution::new(
            crate::Status::Infeasible,
            Some(crate::StopReason::Completed),
            outcome::LpSolutionParts {
                farkas: Some(crate::FarkasProof::new(multipliers, margin)),
                pivots: self.pivots(),
                work_units: self.work_units(),
                ..Default::default()
            },
        ))
    }

    // `v^T b + min -(A^T v)^T x` over declared row sides and active column bounds.
    fn declared_margin(
        &self,
        declared: &[(usize, number::Rational)],
    ) -> Result<number::Rational, crate::LpError> {
        let mut margin = number::Rational::zero();
        let mut residual = vec![number::Rational::zero(); self.model.num_vars()];
        for (slot, mult) in declared {
            let row = self
                .model
                .rows()
                .get(*slot)
                .ok_or_else(|| broken_proof("names an unknown row"))?;
            let (lower, upper) = row.range.map_or((None, None), |range| range.bounds());
            margin += priced(mult, (lower, upper))?;
            for &(col, coeff) in &row.terms {
                let dst = residual
                    .get_mut(col)
                    .ok_or_else(|| broken_proof("names an unknown column"))?;
                *dst = &*dst - &(mult * &number::Rational::from(i128::from(coeff)));
            }
        }
        for (value, &sides) in residual.iter().zip(self.model.prime_bounds()) {
            if !value.is_zero() {
                margin += priced(value, sides)?;
            }
        }
        if !margin.is_positive() {
            return Err(broken_proof("has no positive margin"));
        }

        Ok(margin)
    }
}

// `value` times the side it prices: the lower one when positive, the upper one when negative.
fn priced(
    value: &number::Rational,
    (lower, upper): (Option<i64>, Option<i64>),
) -> Result<number::Rational, crate::LpError> {
    let side = if value.is_positive() { lower } else { upper };

    side.map(|side| value * &number::Rational::from(i128::from(side)))
        .ok_or_else(|| broken_proof("prices an open side"))
}

fn sign_of(value: &number::Rational) -> verify::SignClass {
    if value.is_zero() {
        verify::SignClass::Zero
    } else if value.is_positive() {
        verify::SignClass::Positive
    } else {
        verify::SignClass::Negative
    }
}

fn broken_proof(what: &str) -> crate::LpError {
    crate::LpError::Simplex {
        detail: format!("infeasibility proof {what}"),
    }
}
