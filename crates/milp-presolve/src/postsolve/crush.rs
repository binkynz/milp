//! Exact rational, relaxed, integer, and objective-rank crush/uncrush operations.

use std::cmp::Ordering;

use num_traits::{ToPrimitive as _, Zero as _};

use milp_core::{problem, space};
use milp_exact::number;

use super::super::working;

impl super::Postsolve {
    /// Lifts a reduced exact rational vector into original coordinates losslessly.
    pub fn uncrush_rational(
        &self,
        reduced: &[number::Rational],
    ) -> Result<Vec<number::Rational>, super::PostsolveError> {
        let Some(map) = &self.map else {
            return Ok(reduced.to_vec());
        };
        if reduced.len() != map.reduced_cols {
            return Err(super::PostsolveError::ReducedWidthMismatch {
                got: reduced.len(),
                expected: map.reduced_cols,
            });
        }

        let zero = num_rational::BigRational::zero();
        let mut out: Vec<num_rational::BigRational> = vec![zero.clone(); map.orig_cols];
        for (dst, &fate) in out.iter_mut().zip(map.col_fates.iter()) {
            match fate {
                super::Fate::Kept(red_id) => {
                    if let Some(r) = reduced.get(red_id.slot()) {
                        *dst = r.to_big_rational();
                    }
                }
                super::Fate::Fixed { value, .. } => {
                    *dst = num_rational::BigRational::from_integer(num_bigint::BigInt::from(value));
                }
                super::Fate::Merged { .. }
                | super::Fate::MergedEliminated { .. }
                | super::Fate::Substituted(_) => {}
            }
        }

        for step in map.transforms.iter().rev() {
            match step {
                working::Transform::Merge(m) => {
                    let rem = out
                        .get_mut(m.rep as usize)
                        .map(|dst| std::mem::replace(dst, zero.clone()))
                        .unwrap_or_else(|| zero.clone());
                    let rep_lo_r = num_rational::BigRational::from_integer(
                        num_bigint::BigInt::from(m.rep_lower),
                    );
                    let lo_r = num_rational::BigRational::from_integer(num_bigint::BigInt::from(
                        m.absorbed_lower,
                    ));
                    let hi_r = num_rational::BigRational::from_integer(num_bigint::BigInt::from(
                        m.absorbed_upper,
                    ));
                    let shifted = &rem - &rep_lo_r;
                    let take = if shifted <= lo_r {
                        lo_r
                    } else if shifted >= hi_r {
                        hi_r
                    } else {
                        shifted
                    };
                    let leftover = &rem - &take;
                    if let Some(dst) = out.get_mut(m.absorbed as usize) {
                        *dst = take;
                    }
                    if let Some(dst) = out.get_mut(m.rep as usize) {
                        *dst = leftover;
                    }
                }
                working::Transform::Substitute(formula) => {
                    if formula.denom <= 0 {
                        return Err(super::PostsolveError::SubstitutionFailed {
                            column: formula.column as usize,
                        });
                    }
                    let denom = num_rational::BigRational::from_integer(num_bigint::BigInt::from(
                        formula.denom,
                    ));
                    let mut num = num_rational::BigRational::from_integer(
                        num_bigint::BigInt::from(formula.rhs),
                    );
                    for &(slot, coeff) in &formula.terms {
                        if let Some(val) = out.get(slot as usize) {
                            if val.is_zero() || coeff == 0 {
                                continue;
                            }
                            if coeff == 1 {
                                num += val;
                            } else if coeff == -1 {
                                num -= val;
                            } else {
                                num += val
                                    * num_rational::BigRational::from_integer(
                                        num_bigint::BigInt::from(coeff),
                                    );
                            }
                        }
                    }
                    let val = num / denom;
                    if let Some(dst) = out.get_mut(formula.column as usize) {
                        *dst = val;
                    }
                }
            }
        }

        Ok(out.into_iter().map(number::Rational::from_big).collect())
    }

    /// Lifts a reduced floating-point relaxed primal vector into original coordinates.
    pub fn uncrush_relaxed(
        &self,
        relaxed: &space::Relaxed,
    ) -> Result<space::Relaxed, super::PostsolveError> {
        let Some(map) = &self.map else {
            return Ok(relaxed.clone());
        };
        if relaxed.width() != map.reduced_cols {
            return Err(super::PostsolveError::ReducedWidthMismatch {
                got: relaxed.width(),
                expected: map.reduced_cols,
            });
        }

        let mut out = vec![0.0_f64; map.orig_cols];
        for (dst, &fate) in out.iter_mut().zip(map.col_fates.iter()) {
            match fate {
                super::Fate::Kept(red_id) => {
                    if let Some(val) = relaxed.value(red_id.id()) {
                        *dst = val;
                    }
                }
                super::Fate::Fixed { value, .. } => {
                    *dst = i128::from(value).to_f64().unwrap_or(0.0);
                }
                super::Fate::Merged { .. }
                | super::Fate::MergedEliminated { .. }
                | super::Fate::Substituted(_) => {}
            }
        }

        for step in map.transforms.iter().rev() {
            match step {
                working::Transform::Merge(m) => {
                    let rem = out.get(m.rep as usize).copied().unwrap_or(0.0);
                    let rep_lo_f = i128::from(m.rep_lower).to_f64().unwrap_or(0.0);
                    let lo_f = i128::from(m.absorbed_lower).to_f64().unwrap_or(0.0);
                    let hi_f = i128::from(m.absorbed_upper).to_f64().unwrap_or(0.0);
                    let take = (rem - rep_lo_f).clamp(lo_f, hi_f);
                    if let Some(dst) = out.get_mut(m.absorbed as usize) {
                        *dst = take;
                    }
                    if let Some(dst) = out.get_mut(m.rep as usize) {
                        *dst = rem - take;
                    }
                }
                working::Transform::Substitute(formula) => {
                    if formula.denom <= 0 {
                        return Err(super::PostsolveError::SubstitutionFailed {
                            column: formula.column as usize,
                        });
                    }
                    let denom = (i128::from(formula.denom)).to_f64().unwrap_or(1.0);
                    let mut num = formula.rhs.to_f64().unwrap_or(0.0);
                    for &(slot, coeff) in &formula.terms {
                        let v = out.get(slot as usize).copied().unwrap_or(0.0);
                        num += (i128::from(coeff)).to_f64().unwrap_or(0.0) * v;
                    }
                    if let Some(dst) = out.get_mut(formula.column as usize) {
                        *dst = num / denom;
                    }
                }
            }
        }

        Ok(space::Relaxed::new(out))
    }

    /// Crushes an original rational primal point down onto reduced problem columns.
    pub fn crush_rational(
        &self,
        original: &[number::Rational],
    ) -> Result<Vec<number::Rational>, super::PostsolveError> {
        let Some(map) = &self.map else {
            return Ok(original.to_vec());
        };
        if original.len() != map.orig_cols {
            return Err(super::PostsolveError::OriginalWidthMismatch {
                got: original.len(),
                expected: map.orig_cols,
            });
        }
        let mut agg: Vec<number::Rational> = original.to_vec();
        for step in &map.transforms {
            if let working::Transform::Merge(m) = step {
                let absorbed = m.absorbed as usize;
                let rep = m.rep as usize;
                match rep.cmp(&absorbed) {
                    Ordering::Less => {
                        if let Some((left, right)) = agg.split_at_mut_checked(absorbed)
                            && let (Some(dst), Some(absorbed_v)) =
                                (left.get_mut(rep), right.first())
                        {
                            *dst = &*dst + absorbed_v;
                        }
                    }
                    Ordering::Greater => {
                        if let Some((left, right)) = agg.split_at_mut_checked(rep)
                            && let (Some(absorbed_v), Some(dst)) =
                                (left.get(absorbed), right.first_mut())
                        {
                            *dst = &*dst + absorbed_v;
                        }
                    }
                    Ordering::Equal => {
                        if let Some(dst) = agg.get_mut(rep) {
                            *dst = &*dst + &*dst;
                        }
                    }
                }
            }
        }
        let red = map
            .reduced_to_orig
            .iter()
            .map(|orig_col| {
                agg.get(orig_col.slot())
                    .cloned()
                    .unwrap_or_else(number::Rational::zero)
            })
            .collect();

        Ok(red)
    }

    /// Crushes an original integer primal point down onto reduced problem columns.
    pub fn crush(&self, original: &space::Point) -> Result<space::Point, super::PostsolveError> {
        let Some(map) = &self.map else {
            return Ok(original.clone());
        };
        if original.values().len() != map.orig_cols {
            return Err(super::PostsolveError::OriginalWidthMismatch {
                got: original.values().len(),
                expected: map.orig_cols,
            });
        }
        let mut agg: Vec<i128> = original.values().iter().copied().map(i128::from).collect();
        // Replay merges forward so transitive representative runs accumulate exact sums.
        for step in &map.transforms {
            if let working::Transform::Merge(m) = step {
                let absorbed_v = agg.get(m.absorbed as usize).copied().unwrap_or(0);
                if let Some(dst) = agg.get_mut(m.rep as usize) {
                    *dst = dst.checked_add(absorbed_v).ok_or(
                        super::PostsolveError::SubstitutionFailed {
                            column: m.rep as usize,
                        },
                    )?;
                }
            }
        }
        let mut red = Vec::with_capacity(map.reduced_to_orig.len());
        for &orig_col in &map.reduced_to_orig {
            let val =
                i64::try_from(agg.get(orig_col.slot()).copied().unwrap_or(0)).map_err(|_| {
                    super::PostsolveError::SubstitutionFailed {
                        column: orig_col.slot(),
                    }
                })?;
            red.push(val);
        }

        Ok(space::Point::new(red))
    }

    /// Adjusts an original lexicographic objective rank for reduced-space objective comparisons.
    ///
    /// `level_objectives` maps each position in `rank.levels()` to its owning
    /// [`problem::objective::ObjectiveId`] so offsets follow objective identity even when
    /// levels are reordered or omit an objective.
    pub fn crush_rank(
        &self,
        rank: &space::Rank,
        level_objectives: &[problem::objective::ObjectiveId],
    ) -> Result<space::Rank, super::PostsolveError> {
        let Some(map) = &self.map else {
            return Ok(rank.clone());
        };
        if rank.levels().len() != level_objectives.len() {
            return Err(super::PostsolveError::RankWidthMismatch {
                got: rank.levels().len(),
                expected: level_objectives.len(),
            });
        }
        let mut adjusted = Vec::with_capacity(rank.levels().len());
        for (level, (&lvl_val, &obj_id)) in rank
            .levels()
            .iter()
            .zip(level_objectives.iter())
            .enumerate()
        {
            let shift = map.obj_offsets.get(obj_id.slot()).copied().unwrap_or(0);
            let shifted = if shift == 0 {
                lvl_val
            } else {
                let offset = problem::value::Value::ratio(shift, 1)
                    .ok_or(super::PostsolveError::RankAdjustmentFailed { level })?;
                lvl_val
                    .checked_sub(offset)
                    .ok_or(super::PostsolveError::RankAdjustmentFailed { level })?
            };
            adjusted.push(shifted);
        }

        Ok(space::Rank::new(adjusted, rank.tie().to_vec()))
    }
}
