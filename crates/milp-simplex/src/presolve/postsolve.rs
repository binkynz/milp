//! Exact reversible postsolve stack replaying [`RecoveryOp`] records over [`CertScalar`]
//! (`Value` first, widening to `Rational` under `feature = "bigint"`), with optional outermost
//! [`DualizedModel`] uncrushing.

use milp_core::index::{BitSet, IndexVec};
use milp_core::util::i64_to_f64;

use super::basis_map::BasisMap;
use super::dualize::DualizedModel;
use super::ops::RecoveryOp;
use super::replay::{apply_farkas_op, apply_primal_dual_op, recover_substituted_primal};
use crate::cert::{CertScalar, CertValue};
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
    dualized: Option<DualizedModel>,
}

impl Postsolve {
    /// Creates a postsolve bundle from `map` and recorded LIFO `ops`.
    #[must_use]
    pub const fn new(map: BasisMap, ops: Vec<RecoveryOp>) -> Self {
        Self {
            map,
            ops,
            dualized: None,
        }
    }

    /// Attaches an outermost [`DualizedModel`] uncrush stage for dual-oriented reductions.
    #[must_use]
    pub fn with_dualized(mut self, dualized: DualizedModel) -> Self {
        self.dualized = Some(dualized);
        self
    }

    /// Optional outermost dualization transform attached to this postsolve stack.
    #[must_use]
    pub const fn dualized(&self) -> Option<&DualizedModel> {
        self.dualized.as_ref()
    }

    /// Original-to-reduced basis mapping (in dual space when [`Self::dualized`] is `Some`).
    #[must_use]
    pub const fn basis_map(&self) -> &BasisMap {
        &self.map
    }

    pub(super) const fn orig_row_count(&self) -> usize {
        self.map.orig_row_count
    }

    pub(super) const fn orig_var_count(&self) -> usize {
        self.map.orig_var_count
    }

    /// Recorded reversible undo operations in application order (replayed in reverse).
    #[must_use]
    pub fn ops(&self) -> &[RecoveryOp] {
        &self.ops
    }

    /// Postsolves exact [`CertValue`] primal and minimization-oriented dual vectors (automatically
    /// applying any attached [`DualizedModel`] uncrush stage).
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] or [`Error::ExactOverflow`].
    pub fn postsolve_cert_primal_dual(
        &self,
        red_primal: &IndexVec<LpCol, CertValue>,
        red_dual: &IndexVec<LpRow, CertValue>,
    ) -> Result<PrimalDualPair<CertValue>, Error> {
        CertValue::escalate(
            || {
                Ok(
                    match (
                        CertValue::narrow_vec(red_primal)?,
                        CertValue::narrow_vec(red_dual)?,
                    ) {
                        (Some(p), Some(d)) => {
                            Some(self.postsolve_primal_dual(&p, &d).and_then(|(op, od)| {
                                Ok((
                                    super::replay::map_cert_vec(&op)?,
                                    super::replay::map_cert_vec(&od)?,
                                ))
                            }))
                        }
                        _ => None,
                    },
                )
            },
            #[cfg(feature = "bigint")]
            || {
                let (op, od) = self.postsolve_primal_dual(
                    &CertValue::lift_vec(red_primal)?,
                    &CertValue::lift_vec(red_dual)?,
                )?;
                Ok((
                    super::replay::map_cert_vec(&op)?,
                    super::replay::map_cert_vec(&od)?,
                ))
            },
        )
    }

    /// Postsolves a sparse [`CertValue`] Farkas dual ray.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::InvalidCertificate`], or
    /// [`Error::ExactOverflow`].
    pub fn postsolve_cert_farkas(
        &self,
        red_ray: &[(LpRow, CertValue)],
    ) -> Result<Vec<(LpRow, CertValue)>, Error> {
        CertValue::escalate(
            || {
                Ok(CertValue::narrow_pairs(red_ray).map(|ray| {
                    self.postsolve_farkas(&ray).map(|out| {
                        out.into_iter()
                            .map(|(r, v)| (r, v.to_cert_value()))
                            .collect()
                    })
                }))
            },
            #[cfg(feature = "bigint")]
            || {
                let out = self.postsolve_farkas(&CertValue::lift_pairs(red_ray))?;
                Ok(out
                    .into_iter()
                    .map(|(r, v)| (r, v.to_cert_value()))
                    .collect())
            },
        )
    }

    /// Postsolves an unbounded [`CertValue`] ray `(base_point, ray)`.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::InvalidCertificate`], or
    /// [`Error::ExactOverflow`].
    pub fn postsolve_cert_unbounded_ray(
        &self,
        red_base: &IndexVec<LpCol, CertValue>,
        red_ray: &[(LpCol, CertValue)],
    ) -> Result<UnboundedPair<CertValue>, Error> {
        CertValue::escalate(
            || {
                Ok(
                    match (
                        CertValue::narrow_vec(red_base)?,
                        CertValue::narrow_pairs(red_ray),
                    ) {
                        (Some(b), Some(r)) => {
                            Some(self.postsolve_unbounded_ray(&b, &r).and_then(|(ob, oray)| {
                                Ok((
                                    super::replay::map_cert_vec(&ob)?,
                                    oray.into_iter()
                                        .map(|(c, v)| (c, v.to_cert_value()))
                                        .collect(),
                                ))
                            }))
                        }
                        _ => None,
                    },
                )
            },
            #[cfg(feature = "bigint")]
            || {
                let (ob, oray) = self.postsolve_unbounded_ray(
                    &CertValue::lift_vec(red_base)?,
                    &CertValue::lift_pairs(red_ray),
                )?;
                Ok((
                    super::replay::map_cert_vec(&ob)?,
                    oray.into_iter()
                        .map(|(c, v)| (c, v.to_cert_value()))
                        .collect(),
                ))
            },
        )
    }

    /// Postsolves exact primal and minimization-oriented dual vectors generically over `S`
    /// (applying any attached [`DualizedModel`] uncrush stage).
    pub(crate) fn postsolve_primal_dual<S: CertScalar>(
        &self,
        red_primal: &IndexVec<LpCol, S>,
        red_dual: &IndexVec<LpRow, S>,
    ) -> Result<PrimalDualPair<S>, Error> {
        let (primal, dual) = self.postsolve_inner_primal_dual(red_primal, red_dual)?;
        match &self.dualized {
            Some(d) => d.uncrush_primal_dual(&primal, &dual),
            None => Ok((primal, dual)),
        }
    }

    fn postsolve_inner_primal_dual<S: CertScalar>(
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
    pub(crate) fn postsolve_farkas<S: CertScalar>(
        &self,
        red_ray: &[(LpRow, S)],
    ) -> Result<Vec<(LpRow, S)>, Error> {
        let row_u32 =
            crate::types::checked_u32(self.map.orig_row_count, milp_core::index::TableKind::Rows)?;
        let mut seen = BitSet::new(row_u32);
        let mut dual = IndexVec::try_constant(self.map.orig_row_count, S::zero())?;
        for (red_r, val) in red_ray {
            let orig_r = self.map.orig_row(*red_r).ok_or(Error::DimensionMismatch)?;
            if !seen.insert(orig_r) {
                return Err(Error::InvalidCertificate(
                    crate::types::CertError::DuplicateRow,
                ));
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
    pub(crate) fn postsolve_unbounded_ray<S: CertScalar>(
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
        let var_u32 = crate::types::checked_u32(
            self.map.orig_var_count,
            milp_core::index::TableKind::Columns,
        )?;
        let mut seen = BitSet::new(var_u32);
        let mut ray = IndexVec::try_constant(self.map.orig_var_count, S::zero())?;
        for (red_c, val) in red_ray {
            let orig_c = self.map.orig_col(*red_c).ok_or(Error::DimensionMismatch)?;
            if !seen.insert(orig_c) {
                return Err(Error::InvalidCertificate(
                    crate::types::CertError::DuplicateCol,
                ));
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

    /// Postsolves a reduced dual unboundedness proof and uncrushes it into a sparse Farkas dual
    /// ray for the original primal model (requires [`Self::dualized`] to be `Some`).
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::InvalidCertificate`], or
    /// [`Error::ExactOverflow`].
    pub fn postsolve_cert_unbounded_to_farkas(
        &self,
        red_base: &IndexVec<LpCol, CertValue>,
        red_ray: &[(LpCol, CertValue)],
    ) -> Result<Vec<(LpRow, CertValue)>, Error> {
        CertValue::escalate(
            || {
                Ok(
                    match (
                        CertValue::narrow_vec(red_base)?,
                        CertValue::narrow_pairs(red_ray),
                    ) {
                        (Some(b), Some(r)) => {
                            Some(self.uncrush_unbounded_to_farkas(&b, &r).map(|out| {
                                out.into_iter()
                                    .map(|(row, v)| (row, v.to_cert_value()))
                                    .collect()
                            }))
                        }
                        _ => None,
                    },
                )
            },
            #[cfg(feature = "bigint")]
            || {
                let out = self.uncrush_unbounded_to_farkas(
                    &CertValue::lift_vec(red_base)?,
                    &CertValue::lift_pairs(red_ray),
                )?;
                Ok(out
                    .into_iter()
                    .map(|(row, v)| (row, v.to_cert_value()))
                    .collect())
            },
        )
    }

    pub(crate) fn uncrush_unbounded_to_farkas<S: CertScalar>(
        &self,
        red_base: &IndexVec<LpCol, S>,
        red_ray: &[(LpCol, S)],
    ) -> Result<Vec<(LpRow, S)>, Error> {
        let dualized = self.dualized.as_ref().ok_or(Error::DimensionMismatch)?;
        let (_dual_base, dual_ray) = self.postsolve_unbounded_ray(red_base, red_ray)?;
        dualized.uncrush_farkas(&dual_ray)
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

    pub(super) fn apply_farkas_ops<S: CertScalar>(
        &self,
        dual: &mut IndexVec<LpRow, S>,
    ) -> Result<(), Error> {
        for op in self.ops.iter().rev() {
            apply_farkas_op(op, dual)?;
        }
        Ok(())
    }

    pub(super) fn apply_unbounded_ops<S: CertScalar>(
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
}
