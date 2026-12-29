//! Exact reversible postsolve stack replaying [`RecoveryOp`] records generically over
//! [`PostsolveScalar`] (`Value` first, widening to `Rational` under `feature = "bigint"`).

use milp_core::index::{BitSet, IndexVec, Key};
use milp_core::util::i64_to_f64;
#[cfg(feature = "bigint")]
use milp_exact::Rational;
use milp_exact::value::Value;

use super::basis_map::BasisMap;
use super::ops::RecoveryOp;
use super::replay::{apply_farkas_op, apply_primal_dual_op, recover_substituted_primal};
use super::{PostsolveScalar, RawFarkas, RawRay, RawSolution};
use crate::types::{Error, LpCol, LpRow, Stage};

/// Postsolved exact `(primal, dual)` vector pair.
pub type PrimalDualPair<S> = (IndexVec<LpCol, S>, IndexVec<LpRow, S>);
/// Postsolved exact `(base_point, sparse_ray)` pair.
pub type UnboundedPair<S> = (IndexVec<LpCol, S>, Vec<(LpCol, S)>);

/// Complete postsolve bundle mapping a reduced LP solution or ray back to the original model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Postsolve {
    map: BasisMap,
    ops: Vec<RecoveryOp>,
}

impl Postsolve {
    /// Creates a postsolve bundle from `map` and recorded LIFO `ops`.
    #[must_use]
    pub const fn new(map: BasisMap, ops: Vec<RecoveryOp>) -> Self {
        Self { map, ops }
    }
    /// Original-to-reduced basis mapping.
    #[must_use]
    pub const fn basis_map(&self) -> &BasisMap {
        &self.map
    }
    /// Recorded reversible undo operations in application order (replayed in reverse).
    #[must_use]
    pub fn ops(&self) -> &[RecoveryOp] {
        &self.ops
    }

    /// Postsolves exact primal and minimization-oriented dual vectors generically over `S`.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] or [`Error::ExactOverflow`].
    pub fn postsolve_primal_dual<S: PostsolveScalar>(
        &self,
        red_primal: &IndexVec<LpCol, S>,
        red_dual: &IndexVec<LpRow, S>,
    ) -> Result<PrimalDualPair<S>, Error> {
        if red_primal.len() != self.map.red_var_count()
            || red_dual.len() != self.map.red_row_count()
        {
            return Err(Error::DimensionMismatch);
        }
        let mut primal = IndexVec::try_constant(self.map.orig_var_count, S::zero())?;
        let mut dual = IndexVec::try_constant(self.map.orig_row_count, S::zero())?;
        for (red_c, val) in red_primal.iter() {
            let orig_c = self.map.orig_col(red_c).ok_or(Error::DimensionMismatch)?;
            *primal.get_mut(orig_c).ok_or(Error::DimensionMismatch)? = val.clone();
        }
        for (red_r, val) in red_dual.iter() {
            let orig_r = self.map.orig_row(red_r).ok_or(Error::DimensionMismatch)?;
            *dual.get_mut(orig_r).ok_or(Error::DimensionMismatch)? = val.clone();
        }
        for op in self.ops.iter().rev() {
            apply_primal_dual_op(op, &mut primal, &mut dual)?;
        }
        Ok((primal, dual))
    }

    /// Postsolves a sparse Farkas dual ray generically over `S`.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::InvalidCertificate`], or
    /// [`Error::ExactOverflow`].
    pub fn postsolve_farkas<S: PostsolveScalar>(
        &self,
        red_ray: &[(LpRow, S)],
    ) -> Result<Vec<(LpRow, S)>, Error> {
        let row_u32 =
            u32::try_from(self.map.orig_row_count).map_err(|_| Error::DimensionMismatch)?;
        let mut seen = BitSet::new(row_u32);
        let mut dual = IndexVec::try_constant(self.map.orig_row_count, S::zero())?;
        for (red_r, val) in red_ray {
            let orig_r = self.map.orig_row(*red_r).ok_or(Error::DimensionMismatch)?;
            if !seen.insert(orig_r) {
                return Err(Error::InvalidCertificate("duplicate row in Farkas ray"));
            }
            *dual.get_mut(orig_r).ok_or(Error::DimensionMismatch)? = val.clone();
        }
        self.apply_farkas_ops(&mut dual)?;
        Ok(dual
            .iter()
            .filter_map(|(r, v)| (!v.is_zero()).then_some((r, v.clone())))
            .collect())
    }

    /// Postsolves an unbounded ray `(base_point, ray)` generically over `S`.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::InvalidCertificate`], or
    /// [`Error::ExactOverflow`].
    pub fn postsolve_unbounded_ray<S: PostsolveScalar>(
        &self,
        red_base: &IndexVec<LpCol, S>,
        red_ray: &[(LpCol, S)],
    ) -> Result<UnboundedPair<S>, Error> {
        if red_base.len() != self.map.red_var_count() {
            return Err(Error::DimensionMismatch);
        }
        let mut base = IndexVec::try_constant(self.map.orig_var_count, S::zero())?;
        for (red_c, val) in red_base.iter() {
            let orig_c = self.map.orig_col(red_c).ok_or(Error::DimensionMismatch)?;
            *base.get_mut(orig_c).ok_or(Error::DimensionMismatch)? = val.clone();
        }
        let var_u32 =
            u32::try_from(self.map.orig_var_count).map_err(|_| Error::DimensionMismatch)?;
        let mut seen = BitSet::new(var_u32);
        let mut ray = IndexVec::try_constant(self.map.orig_var_count, S::zero())?;
        for (red_c, val) in red_ray {
            let orig_c = self.map.orig_col(*red_c).ok_or(Error::DimensionMismatch)?;
            if !seen.insert(orig_c) {
                return Err(Error::InvalidCertificate("duplicate column in ray"));
            }
            *ray.get_mut(orig_c).ok_or(Error::DimensionMismatch)? = val.clone();
        }
        self.apply_unbounded_ops(&mut base, &mut ray)?;
        Ok((
            base,
            ray.iter()
                .filter_map(|(c, v)| (!v.is_zero()).then_some((c, v.clone())))
                .collect(),
        ))
    }

    /// Fast floating-point primal postsolve (used for stopped hints).
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] on wrong vector length or [`Error::NumericalFailure`]
    /// if any recovered entry is non-finite.
    pub fn postsolve_f64_primal(
        &self,
        red_primal: &IndexVec<LpCol, f64>,
    ) -> Result<IndexVec<LpCol, f64>, Error> {
        if red_primal.len() != self.map.red_var_count() {
            return Err(Error::DimensionMismatch);
        }
        let mut primal = IndexVec::try_constant(self.map.orig_var_count, 0.0_f64)?;
        for (red_c, &val) in red_primal.iter() {
            let orig_c = self.map.orig_col(red_c).ok_or(Error::DimensionMismatch)?;
            *primal.get_mut(orig_c).ok_or(Error::DimensionMismatch)? = val;
        }
        for op in self.ops.iter().rev() {
            match op {
                RecoveryOp::FixCol { col, value, .. } => {
                    *primal.get_mut(*col).ok_or(Error::DimensionMismatch)? =
                        i64_to_f64(value.get());
                }
                RecoveryOp::ForcingRow { forced_vars, .. } => {
                    for fv in forced_vars {
                        *primal.get_mut(fv.col).ok_or(Error::DimensionMismatch)? =
                            i64_to_f64(fv.value.get());
                    }
                }
                RecoveryOp::SubstituteFreeCol {
                    col,
                    coeff,
                    rhs,
                    row_entries,
                    ..
                } => {
                    let mut acc = i64_to_f64(rhs.get());
                    for &(other, a) in row_entries {
                        acc -= i64_to_f64(a.get())
                            * *primal.get(other).ok_or(Error::DimensionMismatch)?;
                    }
                    *primal.get_mut(*col).ok_or(Error::DimensionMismatch)? =
                        acc / i64_to_f64(coeff.get());
                }
                RecoveryOp::DropRedundantRow { .. }
                | RecoveryOp::TightenBySingletonRow { .. }
                | RecoveryOp::TightenByRow { .. } => {}
            }
        }
        if !primal.as_slice().iter().all(|v| v.is_finite()) {
            return Err(Error::NumericalFailure {
                stage: Stage::Presolve,
            });
        }
        Ok(primal)
    }

    fn apply_farkas_ops<S: PostsolveScalar>(
        &self,
        dual: &mut IndexVec<LpRow, S>,
    ) -> Result<(), Error> {
        for op in self.ops.iter().rev() {
            apply_farkas_op(op, dual)?;
        }
        Ok(())
    }

    fn apply_unbounded_ops<S: PostsolveScalar>(
        &self,
        base: &mut IndexVec<LpCol, S>,
        ray: &mut IndexVec<LpCol, S>,
    ) -> Result<(), Error> {
        for op in self.ops.iter().rev() {
            match op {
                RecoveryOp::FixCol { col, value, .. } => {
                    *base.get_mut(*col).ok_or(Error::DimensionMismatch)? = S::from_i64(value.get());
                    *ray.get_mut(*col).ok_or(Error::DimensionMismatch)? = S::zero();
                }
                RecoveryOp::ForcingRow { forced_vars, .. } => {
                    for fv in forced_vars {
                        *base.get_mut(fv.col).ok_or(Error::DimensionMismatch)? =
                            S::from_i64(fv.value.get());
                        *ray.get_mut(fv.col).ok_or(Error::DimensionMismatch)? = S::zero();
                    }
                }
                RecoveryOp::SubstituteFreeCol {
                    col,
                    coeff,
                    rhs,
                    row_entries,
                    ..
                } => {
                    let b_val = recover_substituted_primal(*coeff, *rhs, row_entries, base)?;
                    *base.get_mut(*col).ok_or(Error::DimensionMismatch)? = b_val;
                    let mut sum = S::zero();
                    for &(other, a) in row_entries {
                        let d = ray.get(other).ok_or(Error::DimensionMismatch)?;
                        if !d.is_zero() {
                            let term = S::from_i64(a.get())
                                .checked_mul(d)
                                .ok_or(Error::ExactOverflow)?;
                            sum = sum.checked_add(&term).ok_or(Error::ExactOverflow)?;
                        }
                    }
                    let d_col = sum
                        .checked_neg()
                        .and_then(|v| v.checked_div(&S::from_i64(coeff.get())))
                        .ok_or(Error::ExactOverflow)?;
                    *ray.get_mut(*col).ok_or(Error::DimensionMismatch)? = d_col;
                }
                RecoveryOp::DropRedundantRow { .. }
                | RecoveryOp::TightenBySingletonRow { .. }
                | RecoveryOp::TightenByRow { .. } => {}
            }
        }
        Ok(())
    }

    pub(super) fn postsolve_terminal_solution(&self) -> Result<RawSolution, Error> {
        match self.terminal_solution_with::<Value>() {
            Ok(sol) => Ok(sol),
            #[cfg(feature = "bigint")]
            Err(Error::ExactOverflow) => self.terminal_solution_with::<Rational>(),
            Err(err) => Err(err),
        }
    }

    fn terminal_solution_with<S: PostsolveScalar>(&self) -> Result<RawSolution, Error> {
        let (p, d) = self.postsolve_primal_dual::<S>(&IndexVec::new(), &IndexVec::new())?;
        Ok(RawSolution {
            primal: map_exact_vec(&p)?,
            dual: map_exact_vec(&d)?,
        })
    }

    pub(super) fn postsolve_terminal_farkas(
        &self,
        orig_ray: &[(LpRow, i64)],
    ) -> Result<RawFarkas, Error> {
        match self.terminal_farkas_with::<Value>(orig_ray) {
            Ok(ray) => Ok(ray),
            #[cfg(feature = "bigint")]
            Err(Error::ExactOverflow) => self.terminal_farkas_with::<Rational>(orig_ray),
            Err(err) => Err(err),
        }
    }

    fn terminal_farkas_with<S: PostsolveScalar>(
        &self,
        orig_ray: &[(LpRow, i64)],
    ) -> Result<RawFarkas, Error> {
        let mut dual = IndexVec::try_constant(self.map.orig_row_count, S::zero())?;
        for &(r, v) in orig_ray {
            *dual.get_mut(r).ok_or(Error::DimensionMismatch)? = S::from_i64(v);
        }
        self.apply_farkas_ops(&mut dual)?;
        Ok(RawFarkas {
            dual_ray: dual
                .iter()
                .filter(|(_, v)| !v.is_zero())
                .map(|(r, v)| (r, v.clone().into_exact_val()))
                .collect(),
        })
    }

    pub(super) fn postsolve_terminal_unbounded(
        &self,
        orig_base: &IndexVec<LpCol, i64>,
        col: LpCol,
        dir: i64,
    ) -> Result<RawRay, Error> {
        match self.terminal_unbounded_with::<Value>(orig_base, col, dir) {
            Ok(ray) => Ok(ray),
            #[cfg(feature = "bigint")]
            Err(Error::ExactOverflow) => {
                self.terminal_unbounded_with::<Rational>(orig_base, col, dir)
            }
            Err(err) => Err(err),
        }
    }

    fn terminal_unbounded_with<S: PostsolveScalar>(
        &self,
        orig_base: &IndexVec<LpCol, i64>,
        col: LpCol,
        dir: i64,
    ) -> Result<RawRay, Error> {
        let mut base = IndexVec::with_capacity(orig_base.len());
        for (_, &v) in orig_base.iter() {
            let _ = base.push(S::from_i64(v))?;
        }
        let mut ray = IndexVec::try_constant(self.map.orig_var_count, S::zero())?;
        *ray.get_mut(col).ok_or(Error::DimensionMismatch)? = S::from_i64(dir);
        self.apply_unbounded_ops(&mut base, &mut ray)?;
        Ok(RawRay {
            base_point: map_exact_vec(&base)?,
            ray: ray
                .iter()
                .filter(|(_, v)| !v.is_zero())
                .map(|(c, v)| (c, v.clone().into_exact_val()))
                .collect(),
        })
    }
}

fn map_exact_vec<K: Key, S: PostsolveScalar>(
    src: &IndexVec<K, S>,
) -> Result<IndexVec<K, super::ExactVal>, Error> {
    let mut out = IndexVec::with_capacity(src.len());
    for (_, v) in src.iter() {
        let _ = out.push(v.clone().into_exact_val())?;
    }
    Ok(out)
}
