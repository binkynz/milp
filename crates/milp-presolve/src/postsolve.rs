//! Lossless bidirectional postsolve mapping between original and reduced problems.
//!
//! Restores original primal points (`Point`, `Rational`, `Relaxed`), evaluates
//! LIFO affine substitution formulas, distributes merged parallel binary runs, and
//! crushes original points and objective ranks onto reduced coordinates cleanly.
//!
//! # References
//!
//! - Erling D. Andersen and Knud D. Andersen (1995). Presolving in linear programming.
//!   Mathematical Programming 71(2):221-245.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

use num_traits::{ToPrimitive as _, Zero as _};

use milp_core::problem;
use milp_core::space;
use milp_exact::number;

use super::{record, working};

/// Fate of one original column inside the presolved problem.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fate {
    /// Column survived presolve under this reduced column identifier.
    Kept(problem::column::Id),
    /// Column was fixed at an exact value under [`record::Fixing`].
    Fixed {
        /// Exact value assigned.
        value: i64,
        /// Fixing justification.
        fixing: record::Fixing,
    },
    /// Column was absorbed into a merged parallel run represented by surviving reduced `into`.
    Merged {
        /// Reduced representative column identifier.
        into: problem::column::Id,
        /// Absorbed column's upper bound at merge time.
        upper: i64,
    },
    /// Column was absorbed into an eliminated parallel run whose representative was later eliminated.
    MergedEliminated {
        /// Original representative column slot whose aggregate sum contains this column.
        rep: problem::column::Id,
        /// Absorbed column's upper bound at merge time.
        upper: i64,
    },
    /// Column was eliminated by an exact substitution formula at `Substitutions[idx]`.
    Substituted(u32),
}

/// Fate of one original constraint in the reduced problem.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RowFate {
    /// Constraint survived under reduced identifier `constraint` with shifted `constant`.
    Kept {
        /// Reduced constraint identifier.
        constraint: problem::constraint::Id,
        /// Sum of fixed column constants folded out of sides.
        constant: i128,
    },
    /// Constraint was retired as tautological or absorbed into domain boxes.
    Removed,
    /// Constraint was absorbed into surviving parallel constraint `into`.
    Joined {
        /// Reduced surviving constraint identifier.
        into: problem::constraint::Id,
    },
}

/// Parallel column run split rule restored during postsolve.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunSplit {
    /// Reduced representative column slot holding aggregate sum.
    pub reduced_rep: problem::column::Id,
    /// Original representative column slot receiving the remainder.
    pub orig_rep: problem::column::Id,
    /// Representative column's own pre-merge lower bound.
    pub orig_rep_lower: i64,
    /// Representative column's own pre-merge upper bound.
    pub orig_rep_upper: i64,
    /// Flattened absorbed original `(col, lower_hint, upper_hint)` members sharing the run.
    pub members: Vec<(problem::column::Id, i64, i64)>,
}

/// Postsolve reconstruction error.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PostsolveError {
    /// Reduced vector length disagrees with expected reduced column count.
    #[error("reduced point length {got} does not match expected {expected}")]
    ReducedWidthMismatch {
        /// Supplied length.
        got: usize,
        /// Expected reduced column count.
        expected: usize,
    },
    /// Original point length disagrees with expected original column count.
    #[error("original point length {got} does not match expected {expected}")]
    OriginalWidthMismatch {
        /// Supplied length.
        got: usize,
        /// Expected original column count.
        expected: usize,
    },
    /// Integral substitution produced a non-integral or overflowing value.
    #[error("substitution for original column {column} violated exact integer arithmetic")]
    SubstitutionFailed {
        /// Target original column slot.
        column: usize,
    },
    /// Objective rank level count disagreed with the supplied objective mapping.
    #[error("rank level count {got} does not match expected {expected}")]
    RankWidthMismatch {
        /// Supplied rank level count.
        got: usize,
        /// Expected objective mapping length.
        expected: usize,
    },
    /// Adjusting a rank level by its objective offset overflowed exact arithmetic.
    #[error("rank offset adjustment failed at level {level}")]
    RankAdjustmentFailed {
        /// Zero-based rank level index.
        level: usize,
    },
}

/// Internal bidirectional reconstruction map.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PostsolveMap {
    /// Original column count.
    pub orig_cols: usize,
    /// Reduced column count.
    pub reduced_cols: usize,
    /// Fate per original column (`0..orig_cols`).
    pub col_fates: Vec<Fate>,
    /// Fate per original constraint (`0..orig_constraints`).
    pub row_fates: Vec<RowFate>,
    /// Original column index per reduced column (`0..reduced_cols`).
    pub reduced_to_orig: Vec<problem::column::Id>,
    /// Substitution formulas evaluated in reverse (LIFO) order during uncrush.
    pub substitutions: Vec<working::Formula>,
    /// Chronological transforms (substitutions and merges) inverted strictly LIFO during uncrush.
    pub transforms: Vec<working::Transform>,
    /// Exact original objective offsets accumulated during column folding.
    pub obj_offsets: Vec<i128>,
    /// Merged parallel column runs expanded back into originals during uncrush.
    pub runs: Vec<RunSplit>,
}

/// Bidirectional postsolve map lifting reduced points back to original space cleanly.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Postsolve {
    map: Option<PostsolveMap>,
    records: Vec<record::Record>,
}

impl Postsolve {
    /// Returns an identity postsolve for unreduced problems.
    #[must_use]
    pub fn identity() -> Self {
        Self {
            map: None,
            records: Vec::new(),
        }
    }

    /// Constructs a [`Postsolve`] from a compiled [`PostsolveMap`] and reduction records.
    #[must_use]
    pub fn from_map(map: PostsolveMap, records: Vec<record::Record>) -> Self {
        Self {
            map: Some(map),
            records,
        }
    }

    /// Returns `true` when this postsolve is the identity mapping.
    #[must_use]
    pub const fn is_identity(&self) -> bool {
        self.map.is_none()
    }

    /// Returns chronological presolve reduction records.
    #[must_use]
    pub fn records(&self) -> &[record::Record] {
        &self.records
    }

    /// Returns column fates if reduced.
    #[must_use]
    pub fn column_fates(&self) -> Option<&[Fate]> {
        self.map.as_ref().map(|m| m.col_fates.as_slice())
    }

    /// Returns constraint fates if reduced.
    #[must_use]
    pub fn row_fates(&self) -> Option<&[RowFate]> {
        self.map.as_ref().map(|m| m.row_fates.as_slice())
    }

    /// Number of reduced columns expected by `uncrush`.
    #[must_use]
    pub fn reduced_width(&self) -> Option<usize> {
        self.map.as_ref().map(|m| m.reduced_cols)
    }

    /// Number of original columns produced by `uncrush`.
    #[must_use]
    pub fn original_width(&self) -> Option<usize> {
        self.map.as_ref().map(|m| m.orig_cols)
    }

    /// Returns the original column identifier corresponding 1-to-1 to `reduced_col`
    /// if it survived presolve unmerged (`Fate::Kept`), or `None` if merged or substituted.
    #[must_use]
    pub fn unmerged_original_column(
        &self,
        reduced_col: problem::column::Id,
    ) -> Option<problem::column::Id> {
        let Some(map) = &self.map else {
            return Some(reduced_col);
        };
        let orig_col = *map.reduced_to_orig.get(reduced_col.slot())?;
        let fate = map.col_fates.get(orig_col.slot())?;
        if !matches!(fate, Fate::Kept(rc) if *rc == reduced_col) {
            return None;
        }
        if map.runs.iter().any(|r| r.reduced_rep == reduced_col)
            || map.transforms.iter().any(|step| {
                matches!(step, working::Transform::Merge(m) if m.rep as usize == orig_col.slot())
            })
        {
            return None;
        }

        Some(orig_col)
    }

    /// Objective constant shifts `c_orig^T x_orig = c_red^T x_red + obj_offset`.
    #[must_use]
    pub fn objective_offsets(&self) -> Option<&[i128]> {
        self.map.as_ref().map(|m| m.obj_offsets.as_slice())
    }

    /// Merged parallel column runs expanded during uncrush.
    #[must_use]
    pub fn runs(&self) -> &[RunSplit] {
        self.map.as_ref().map_or(&[], |m| m.runs.as_slice())
    }

    /// Lifts a reduced integer primal `point` back into original problem coordinates,
    /// returning an exact error on invalid dimensions or divisibility failure.
    pub fn try_uncrush(&self, point: &space::Point) -> Result<space::Point, PostsolveError> {
        let Some(map) = &self.map else {
            return Ok(point.clone());
        };
        let red_vals = point.values();
        if red_vals.len() != map.reduced_cols {
            return Err(PostsolveError::ReducedWidthMismatch {
                got: red_vals.len(),
                expected: map.reduced_cols,
            });
        }

        let mut out = vec![0_i128; map.orig_cols];
        for (idx, &fate) in map.col_fates.iter().enumerate() {
            match fate {
                Fate::Kept(red_id) => {
                    let v = red_vals.get(red_id.slot()).copied().unwrap_or(0);
                    if let Some(o) = out.get_mut(idx) {
                        *o = i128::from(v);
                    }
                }
                Fate::Fixed { value, .. } => {
                    if let Some(o) = out.get_mut(idx) {
                        *o = i128::from(value);
                    }
                }
                Fate::Merged { .. } | Fate::MergedEliminated { .. } | Fate::Substituted(_) => {}
            }
        }

        // Replay substitutions and parallel merges in strict reverse chronological (LIFO) order
        // so representatives fixed or substituted after absorbing parallel runs split cleanly.
        for step in map.transforms.iter().rev() {
            match step {
                working::Transform::Merge(m) => {
                    let rem = out.get(m.rep as usize).copied().unwrap_or(0);
                    let shifted = rem.checked_sub(i128::from(m.rep_lower)).ok_or(
                        PostsolveError::SubstitutionFailed {
                            column: m.rep as usize,
                        },
                    )?;
                    let take =
                        shifted.clamp(i128::from(m.absorbed_lower), i128::from(m.absorbed_upper));
                    let leftover =
                        rem.checked_sub(take)
                            .ok_or(PostsolveError::SubstitutionFailed {
                                column: m.rep as usize,
                            })?;
                    if let Some(o) = out.get_mut(m.absorbed as usize) {
                        *o = take;
                    }
                    if let Some(o) = out.get_mut(m.rep as usize) {
                        *o = leftover;
                    }
                }
                working::Transform::Substitute(formula) => {
                    if formula.denom <= 0 {
                        return Err(PostsolveError::SubstitutionFailed {
                            column: formula.column as usize,
                        });
                    }
                    let denom = i128::from(formula.denom);
                    let mut num = formula.rhs;
                    for &(slot, coeff) in &formula.terms {
                        let x = out.get(slot as usize).copied().unwrap_or(0);
                        num = num
                            .checked_add(i128::from(coeff).checked_mul(x).ok_or(
                                PostsolveError::SubstitutionFailed {
                                    column: formula.column as usize,
                                },
                            )?)
                            .ok_or(PostsolveError::SubstitutionFailed {
                                column: formula.column as usize,
                            })?;
                    }
                    if num % denom != 0 {
                        return Err(PostsolveError::SubstitutionFailed {
                            column: formula.column as usize,
                        });
                    }
                    let val = num / denom;
                    if let Some(o) = out.get_mut(formula.column as usize) {
                        *o = val;
                    }
                }
            }
        }

        let mut i64_out = Vec::with_capacity(map.orig_cols);
        for (col_idx, v) in out.into_iter().enumerate() {
            let v64 = i64::try_from(v)
                .map_err(|_| PostsolveError::SubstitutionFailed { column: col_idx })?;
            i64_out.push(v64);
        }

        Ok(space::Point::new(i64_out))
    }

    /// Lifts a reduced exact rational vector into original coordinates losslessly.
    pub fn uncrush_rational(
        &self,
        reduced: &[number::Rational],
    ) -> Result<Vec<number::Rational>, PostsolveError> {
        let Some(map) = &self.map else {
            return Ok(reduced.to_vec());
        };
        if reduced.len() != map.reduced_cols {
            return Err(PostsolveError::ReducedWidthMismatch {
                got: reduced.len(),
                expected: map.reduced_cols,
            });
        }

        let mut out: Vec<num_rational::BigRational> =
            vec![num_rational::BigRational::zero(); map.orig_cols];
        for (idx, &fate) in map.col_fates.iter().enumerate() {
            match fate {
                Fate::Kept(red_id) => {
                    if let (Some(r), Some(dst)) = (reduced.get(red_id.slot()), out.get_mut(idx)) {
                        *dst = r.to_big_rational();
                    }
                }
                Fate::Fixed { value, .. } => {
                    if let Some(dst) = out.get_mut(idx) {
                        *dst = num_rational::BigRational::from_integer(num_bigint::BigInt::from(
                            value,
                        ));
                    }
                }
                Fate::Merged { .. } | Fate::MergedEliminated { .. } | Fate::Substituted(_) => {}
            }
        }

        let zero = num_rational::BigRational::zero();
        for step in map.transforms.iter().rev() {
            match step {
                working::Transform::Merge(m) => {
                    let rem = out
                        .get(m.rep as usize)
                        .cloned()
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
                    if let Some(dst) = out.get_mut(m.absorbed as usize) {
                        *dst = take.clone();
                    }
                    if let Some(dst) = out.get_mut(m.rep as usize) {
                        *dst = rem - take;
                    }
                }
                working::Transform::Substitute(formula) => {
                    if formula.denom <= 0 {
                        return Err(PostsolveError::SubstitutionFailed {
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
                            num += val
                                * num_rational::BigRational::from_integer(
                                    num_bigint::BigInt::from(coeff),
                                );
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
    ) -> Result<space::Relaxed, PostsolveError> {
        let Some(map) = &self.map else {
            return Ok(relaxed.clone());
        };
        if relaxed.width() != map.reduced_cols {
            return Err(PostsolveError::ReducedWidthMismatch {
                got: relaxed.width(),
                expected: map.reduced_cols,
            });
        }

        let mut out = vec![0.0_f64; map.orig_cols];
        for (idx, &fate) in map.col_fates.iter().enumerate() {
            match fate {
                Fate::Kept(red_id) => {
                    if let Some(val) = relaxed.value(red_id)
                        && let Some(dst) = out.get_mut(idx)
                    {
                        *dst = val;
                    }
                }
                Fate::Fixed { value, .. } => {
                    if let Some(dst) = out.get_mut(idx) {
                        *dst = i128::from(value).to_f64().unwrap_or(0.0);
                    }
                }
                Fate::Merged { .. } | Fate::MergedEliminated { .. } | Fate::Substituted(_) => {}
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
                        return Err(PostsolveError::SubstitutionFailed {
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
    ) -> Result<Vec<number::Rational>, PostsolveError> {
        let Some(map) = &self.map else {
            return Ok(original.to_vec());
        };
        if original.len() != map.orig_cols {
            return Err(PostsolveError::OriginalWidthMismatch {
                got: original.len(),
                expected: map.orig_cols,
            });
        }
        let mut agg: Vec<number::Rational> = original.to_vec();
        for step in &map.transforms {
            if let working::Transform::Merge(m) = step
                && let Some(absorbed_v) = agg.get(m.absorbed as usize).cloned()
                && let Some(dst) = agg.get_mut(m.rep as usize)
            {
                *dst = &*dst + &absorbed_v;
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
    pub fn crush(&self, original: &space::Point) -> Result<space::Point, PostsolveError> {
        let Some(map) = &self.map else {
            return Ok(original.clone());
        };
        if original.values().len() != map.orig_cols {
            return Err(PostsolveError::OriginalWidthMismatch {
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
                    *dst =
                        dst.checked_add(absorbed_v)
                            .ok_or(PostsolveError::SubstitutionFailed {
                                column: m.rep as usize,
                            })?;
                }
            }
        }
        let mut red = Vec::with_capacity(map.reduced_to_orig.len());
        for &orig_col in &map.reduced_to_orig {
            let val =
                i64::try_from(agg.get(orig_col.slot()).copied().unwrap_or(0)).map_err(|_| {
                    PostsolveError::SubstitutionFailed {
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
    ) -> Result<space::Rank, PostsolveError> {
        let Some(map) = &self.map else {
            return Ok(rank.clone());
        };
        if rank.levels().len() != level_objectives.len() {
            return Err(PostsolveError::RankWidthMismatch {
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
                    .ok_or(PostsolveError::RankAdjustmentFailed { level })?;
                lvl_val
                    .checked_sub(offset)
                    .ok_or(PostsolveError::RankAdjustmentFailed { level })?
            };
            adjusted.push(shifted);
        }

        Ok(space::Rank::new(adjusted, rank.tie().to_vec()))
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{problem, space};

    use crate::working;

    #[test]
    fn crush_returns_substitution_failed_on_i64_merge_overflow() {
        let c0 = problem::column::Id::new(0);
        let c1 = problem::column::Id::new(1);
        let map = super::PostsolveMap {
            orig_cols: 2,
            reduced_cols: 1,
            col_fates: vec![
                super::Fate::Kept(problem::column::Id::new(0)),
                super::Fate::Merged {
                    into: problem::column::Id::new(0),
                    upper: i64::MAX,
                },
            ],
            row_fates: Vec::new(),
            reduced_to_orig: vec![c0],
            substitutions: Vec::new(),
            transforms: vec![working::Transform::Merge(working::ParallelMerge {
                absorbed: c1.slot() as u32,
                rep: c0.slot() as u32,
                absorbed_lower: 0,
                absorbed_upper: i64::MAX,
                rep_lower: 0,
            })],
            obj_offsets: Vec::new(),
            runs: Vec::new(),
        };
        let post = super::Postsolve::from_map(map, Vec::new());
        let orig = space::Point::new(vec![i64::MAX, 1]);
        assert_eq!(
            post.crush(&orig),
            Err(super::PostsolveError::SubstitutionFailed { column: c0.slot() })
        );
    }

    #[test]
    fn uncrush_methods_reject_non_positive_formula_denom() {
        let c0 = problem::column::Id::new(0);
        for bad_denom in [0_i64, -1_i64] {
            let formula = working::Formula {
                column: 1,
                denom: bad_denom,
                rhs: 0,
                terms: vec![(0, 1)],
            };
            let map = super::PostsolveMap {
                orig_cols: 2,
                reduced_cols: 1,
                col_fates: vec![super::Fate::Kept(c0), super::Fate::Substituted(0)],
                row_fates: Vec::new(),
                reduced_to_orig: vec![c0],
                substitutions: vec![formula.clone()],
                transforms: vec![working::Transform::Substitute(formula)],
                obj_offsets: Vec::new(),
                runs: Vec::new(),
            };
            let post = super::Postsolve::from_map(map, Vec::new());
            let expected_err = super::PostsolveError::SubstitutionFailed { column: 1 };

            assert_eq!(
                post.try_uncrush(&space::Point::new(vec![1])),
                Err(expected_err.clone())
            );
            assert_eq!(
                post.uncrush_rational(&[milp_exact::number::Rational::one()]),
                Err(expected_err.clone())
            );
            assert_eq!(
                post.uncrush_relaxed(&space::Relaxed::new(vec![1.0])),
                Err(expected_err)
            );
        }
    }

    #[test]
    fn try_uncrush_merge_uses_checked_sub_on_overflow() {
        let c0 = problem::column::Id::new(0);
        let c1 = problem::column::Id::new(1);
        let c2 = problem::column::Id::new(2);
        let map = super::PostsolveMap {
            orig_cols: 3,
            reduced_cols: 1,
            col_fates: vec![
                super::Fate::Kept(c0),
                super::Fate::Substituted(0),
                super::Fate::Merged {
                    into: c1,
                    upper: 10,
                },
            ],
            row_fates: Vec::new(),
            reduced_to_orig: vec![c0],
            substitutions: Vec::new(),
            transforms: vec![
                working::Transform::Merge(working::ParallelMerge {
                    absorbed: 2,
                    rep: 1,
                    absorbed_lower: 0,
                    absorbed_upper: 10,
                    rep_lower: 1,
                }),
                working::Transform::Substitute(working::Formula {
                    column: 1,
                    denom: 1,
                    rhs: i128::MIN,
                    terms: Vec::new(),
                }),
            ],
            obj_offsets: Vec::new(),
            runs: Vec::new(),
        };
        let post = super::Postsolve::from_map(map, Vec::new());
        assert_eq!(
            post.try_uncrush(&space::Point::new(vec![0])),
            Err(super::PostsolveError::SubstitutionFailed { column: c1.slot() })
        );
        let _ = c2;
    }

    #[test]
    fn crush_rank_maps_objective_ids_and_checks_overflow() {
        let c0 = problem::column::Id::new(0);
        let map = super::PostsolveMap {
            orig_cols: 1,
            reduced_cols: 1,
            col_fates: vec![super::Fate::Kept(c0)],
            row_fates: Vec::new(),
            reduced_to_orig: vec![c0],
            substitutions: Vec::new(),
            transforms: Vec::new(),
            obj_offsets: vec![10, 200, i128::MIN],
            runs: Vec::new(),
        };
        let post = super::Postsolve::from_map(map, Vec::new());
        let o0 = problem::objective::ObjectiveId::new(0);
        let o1 = problem::objective::ObjectiveId::new(1);
        let o2 = problem::objective::ObjectiveId::new(2);

        // Reordered levels omitting o0: level 0 -> o1 (offset 200).
        let rank = space::Rank::new(vec![problem::value::Value::from(500_i128)], Vec::new());
        let crushed = post.crush_rank(&rank, &[o1]).expect("crush_rank");
        assert_eq!(crushed.levels(), &[problem::value::Value::from(300_i128)]);

        // Width mismatch fails loudly.
        assert_eq!(
            post.crush_rank(&rank, &[o0, o1]),
            Err(super::PostsolveError::RankWidthMismatch {
                got: 1,
                expected: 2,
            })
        );

        // i128::MIN offset fails loudly instead of silently leaving level unshifted.
        let zero_rank = space::Rank::new(vec![problem::value::Value::from(0_i128)], Vec::new());
        assert_eq!(
            post.crush_rank(&zero_rank, &[o2]),
            Err(super::PostsolveError::RankAdjustmentFailed { level: 0 })
        );
    }

    #[test]
    fn try_uncrush_reports_width_mismatch_and_non_integral_substitution() {
        let c0 = problem::column::Id::new(0);
        let formula = working::Formula {
            column: 1,
            denom: 2,
            rhs: 1,
            terms: vec![(0, 1)],
        };
        let map = super::PostsolveMap {
            orig_cols: 2,
            reduced_cols: 1,
            col_fates: vec![super::Fate::Kept(c0), super::Fate::Substituted(0)],
            row_fates: Vec::new(),
            reduced_to_orig: vec![c0],
            substitutions: vec![formula.clone()],
            transforms: vec![working::Transform::Substitute(formula)],
            obj_offsets: Vec::new(),
            runs: Vec::new(),
        };
        let post = super::Postsolve::from_map(map, Vec::new());

        assert_eq!(
            post.try_uncrush(&space::Point::new(vec![])),
            Err(super::PostsolveError::ReducedWidthMismatch {
                got: 0,
                expected: 1,
            })
        );
        // (1 + 2) % 2 != 0 must fail loudly rather than returning a zero vector.
        assert_eq!(
            post.try_uncrush(&space::Point::new(vec![2])),
            Err(super::PostsolveError::SubstitutionFailed { column: 1 })
        );
        assert_eq!(
            post.try_uncrush(&space::Point::new(vec![3])),
            Ok(space::Point::new(vec![3, 2]))
        );
    }
}
