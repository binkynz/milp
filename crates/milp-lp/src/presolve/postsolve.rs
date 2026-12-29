//! Exact reversible postsolve stack replaying [`RecoveryOp`] records over [`CertScalar`]
//! (`Value` first, widening to `Rational` under `feature = "bigint"`), typed by orientation so
//! invalid primal/dualized operations cannot compile.

mod replay;

use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::{Coeff, NonZeroCoeff, Sign};
use milp_core::index::{BitSet, IndexVec, Key, TableKind};
#[cfg(feature = "bigint")]
use milp_exact::Rational;
use milp_exact::value::Value;

use super::basis_map::BasisMap;
use super::dualize::DualizedModel;
use super::ops::RecoveryOp;
use super::{Orientation, RawFarkas, RawRay, RawSolution};
use crate::cert::{CertScalar, CertValue, Verifier as value};
use crate::error::{CertError, Error};

/// Postsolved exact `(primal, dual)` vector pair.
pub(crate) type PrimalDualPair<S> = (IndexVec<LpCol, S>, IndexVec<LpRow, S>);
/// Postsolved exact `(base_point, sparse_ray)` pair.
pub(crate) type UnboundedPair<S> = (IndexVec<LpCol, S>, Vec<(LpCol, S)>);

/// Primal-oriented postsolve stack mapping a reduced LP back to the original primal model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PrimalPostsolve {
    map: BasisMap,
    ops: Vec<RecoveryOp>,
}

impl PrimalPostsolve {
    /// Creates a primal postsolve stack from `map` and recorded LIFO `ops`.
    #[must_use]
    pub(crate) const fn new(map: BasisMap, ops: Vec<RecoveryOp>) -> Self {
        Self { map, ops }
    }

    /// Original-to-reduced basis mapping.
    #[must_use]
    pub(crate) const fn basis_map(&self) -> &BasisMap {
        &self.map
    }

    pub(super) fn orig_row_count(&self) -> usize {
        self.map.orig_row_count()
    }

    pub(super) fn orig_var_count(&self) -> usize {
        self.map.orig_var_count()
    }

    pub(super) fn ops(&self) -> &[RecoveryOp] {
        &self.ops
    }

    /// Postsolves exact [`CertValue`] primal and minimization-oriented dual vectors.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] or [`Error::ExactOverflow`].
    pub(crate) fn postsolve_cert_primal_dual(
        &self,
        red_primal: &IndexVec<LpCol, CertValue>,
        red_dual: &IndexVec<LpRow, CertValue>,
    ) -> Result<PrimalDualPair<CertValue>, Error> {
        value::escalate(
            || {
                Ok(
                    match (value::narrow_vec(red_primal)?, value::narrow_vec(red_dual)?) {
                        (Some(p), Some(d)) => {
                            Some(self.postsolve_primal_dual(&p, &d).and_then(|(op, od)| {
                                Ok((Self::map_cert_vec(&op)?, Self::map_cert_vec(&od)?))
                            }))
                        }
                        _ => None,
                    },
                )
            },
            #[cfg(feature = "bigint")]
            || {
                let (op, od) = self.postsolve_primal_dual(
                    &value::lift_vec(red_primal)?,
                    &value::lift_vec(red_dual)?,
                )?;
                Ok((Self::map_cert_vec(&op)?, Self::map_cert_vec(&od)?))
            },
        )
    }

    /// Postsolves a sparse [`CertValue`] Farkas dual ray.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::InvalidCertificate`], or
    /// [`Error::ExactOverflow`].
    pub(crate) fn postsolve_cert_farkas(
        &self,
        red_ray: &[(LpRow, CertValue)],
    ) -> Result<Vec<(LpRow, CertValue)>, Error> {
        value::escalate(
            || {
                Ok(value::narrow_pairs(red_ray).map(|ray| {
                    self.postsolve_farkas(&ray).map(|out| {
                        out.into_iter()
                            .map(|(r, v)| (r, v.to_cert_value()))
                            .collect()
                    })
                }))
            },
            #[cfg(feature = "bigint")]
            || {
                let out = self.postsolve_farkas(&value::lift_pairs(red_ray))?;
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
    pub(crate) fn postsolve_cert_unbounded_ray(
        &self,
        red_base: &IndexVec<LpCol, CertValue>,
        red_ray: &[(LpCol, CertValue)],
    ) -> Result<UnboundedPair<CertValue>, Error> {
        value::escalate(
            || {
                Ok(
                    match (value::narrow_vec(red_base)?, value::narrow_pairs(red_ray)) {
                        (Some(b), Some(r)) => {
                            Some(self.postsolve_unbounded_ray(&b, &r).and_then(|(ob, oray)| {
                                Ok((
                                    Self::map_cert_vec(&ob)?,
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
                    &value::lift_vec(red_base)?,
                    &value::lift_pairs(red_ray),
                )?;
                Ok((
                    Self::map_cert_vec(&ob)?,
                    oray.into_iter()
                        .map(|(c, v)| (c, v.to_cert_value()))
                        .collect(),
                ))
            },
        )
    }

    /// Postsolves a sparse [`CertValue`] dual-Farkas (improving recession) ray without requiring a
    /// feasible base point.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::InvalidCertificate`], or
    /// [`Error::ExactOverflow`].
    pub(crate) fn postsolve_cert_dual_farkas(
        &self,
        red_ray: &[(LpCol, CertValue)],
    ) -> Result<Vec<(LpCol, CertValue)>, Error> {
        value::escalate(
            || {
                Ok(value::narrow_pairs(red_ray).map(|ray| {
                    self.postsolve_dual_farkas(&ray).map(|out| {
                        out.into_iter()
                            .map(|(c, v)| (c, v.to_cert_value()))
                            .collect()
                    })
                }))
            },
            #[cfg(feature = "bigint")]
            || {
                let out = self.postsolve_dual_farkas(&value::lift_pairs(red_ray))?;
                Ok(out
                    .into_iter()
                    .map(|(c, v)| (c, v.to_cert_value()))
                    .collect())
            },
        )
    }

    /// Postsolves exact primal and minimization-oriented dual vectors generically over `S`.
    pub(crate) fn postsolve_primal_dual<S: CertScalar>(
        &self,
        red_primal: &IndexVec<LpCol, S>,
        red_dual: &IndexVec<LpRow, S>,
    ) -> Result<PrimalDualPair<S>, Error> {
        if red_primal.len() != self.map.red_var_count()
            || red_dual.len() != self.map.red_row_count()
        {
            return Err(Error::DimensionMismatch);
        }
        let mut primal = IndexVec::try_constant(self.orig_var_count(), S::zero())?;
        let mut dual = IndexVec::try_constant(self.orig_row_count(), S::zero())?;
        for (red_c, val) in red_primal.iter() {
            let orig_c = self.map.orig_col(red_c).ok_or(Error::DimensionMismatch)?;
            *primal.get_mut(orig_c).ok_or(Error::DimensionMismatch)? = val.clone();
        }
        for (red_r, val) in red_dual.iter() {
            let orig_r = self.map.orig_row(red_r).ok_or(Error::DimensionMismatch)?;
            *dual.get_mut(orig_r).ok_or(Error::DimensionMismatch)? = val.clone();
        }
        for op in self.ops.iter().rev() {
            Self::apply_primal_dual_op(op, &mut primal, &mut dual)?;
        }
        Ok((primal, dual))
    }

    /// Postsolves a sparse Farkas dual ray generically over `S`.
    pub(crate) fn postsolve_farkas<S: CertScalar>(
        &self,
        red_ray: &[(LpRow, S)],
    ) -> Result<Vec<(LpRow, S)>, Error> {
        let row_u32 = TableKind::Rows.check_u32(self.orig_row_count())?;
        let mut seen = BitSet::new(row_u32);
        let mut dual = IndexVec::try_constant(self.orig_row_count(), S::zero())?;
        for (red_r, val) in red_ray {
            let orig_r = self.map.orig_row(*red_r).ok_or(Error::DimensionMismatch)?;
            if !seen.insert(orig_r) {
                return Err(Error::InvalidCertificate(CertError::DuplicateRow));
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
        let mut base = IndexVec::try_constant(self.orig_var_count(), S::zero())?;
        for (red_c, val) in red_base.iter() {
            let orig_c = self.map.orig_col(red_c).ok_or(Error::DimensionMismatch)?;
            *base.get_mut(orig_c).ok_or(Error::DimensionMismatch)? = val.clone();
        }
        let mut ray = self.scatter_col_ray(red_ray)?;
        self.apply_unbounded_ops(&mut base, &mut ray)?;
        Ok((
            base,
            ray.iter()
                .filter_map(|(c, v)| (!v.is_zero()).then_some((c, v.clone())))
                .collect(),
        ))
    }

    /// Postsolves a sparse improving recession ray generically over `S` without a base point.
    pub(crate) fn postsolve_dual_farkas<S: CertScalar>(
        &self,
        red_ray: &[(LpCol, S)],
    ) -> Result<Vec<(LpCol, S)>, Error> {
        let mut ray = self.scatter_col_ray(red_ray)?;
        self.apply_ray_ops(&mut ray)?;
        Ok(ray
            .iter()
            .filter_map(|(c, v)| (!v.is_zero()).then_some((c, v.clone())))
            .collect())
    }

    fn scatter_col_ray<S: CertScalar>(
        &self,
        red_ray: &[(LpCol, S)],
    ) -> Result<IndexVec<LpCol, S>, Error> {
        let var_u32 = TableKind::Columns.check_u32(self.orig_var_count())?;
        let mut seen = BitSet::new(var_u32);
        let mut ray = IndexVec::try_constant(self.orig_var_count(), S::zero())?;
        for (red_c, val) in red_ray {
            let orig_c = self.map.orig_col(*red_c).ok_or(Error::DimensionMismatch)?;
            if !seen.insert(orig_c) {
                return Err(Error::InvalidCertificate(CertError::DuplicateCol));
            }
            *ray.get_mut(orig_c).ok_or(Error::DimensionMismatch)? = val.clone();
        }
        Ok(ray)
    }

    /// Fast floating-point primal postsolve (available only on primal postsolve stacks).
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] on wrong vector length or [`Error::NumericalFailure`]
    /// if any recovered entry is non-finite.
    pub(crate) fn postsolve_f64_primal(
        &self,
        red_primal: &IndexVec<LpCol, f64>,
    ) -> Result<IndexVec<LpCol, f64>, Error> {
        if red_primal.len() != self.map.red_var_count() {
            return Err(Error::DimensionMismatch);
        }
        let mut primal = IndexVec::try_constant(self.orig_var_count(), 0.0_f64)?;
        for (red_c, &val) in red_primal.iter() {
            let orig_c = self.map.orig_col(red_c).ok_or(Error::DimensionMismatch)?;
            *primal.get_mut(orig_c).ok_or(Error::DimensionMismatch)? = val;
        }
        Self::apply_f64_primal_all(&self.ops, &mut primal)?;
        Ok(primal)
    }

    pub(super) fn map_cert_vec<K: Key, S: CertScalar>(
        src: &IndexVec<K, S>,
    ) -> Result<IndexVec<K, CertValue>, Error> {
        let mut out = IndexVec::with_capacity(src.len());
        for (_, v) in src.iter() {
            let _ = out.push(v.to_cert_value())?;
        }
        Ok(out)
    }

    pub(crate) fn postsolve_terminal_solution(&self) -> Result<RawSolution, Error> {
        value::escalate(
            || Ok(Some(self.terminal_solution_with::<Value>())),
            #[cfg(feature = "bigint")]
            || self.terminal_solution_with::<Rational>(),
        )
    }

    fn terminal_solution_with<S: CertScalar>(&self) -> Result<RawSolution, Error> {
        let (p, d) = self.postsolve_primal_dual::<S>(&IndexVec::new(), &IndexVec::new())?;
        Ok(RawSolution {
            primal: Self::map_cert_vec(&p)?,
            dual: Self::map_cert_vec(&d)?,
        })
    }

    pub(crate) fn postsolve_terminal_farkas(
        &self,
        orig_ray: &[(LpRow, NonZeroCoeff)],
    ) -> Result<RawFarkas, Error> {
        value::escalate(
            || Ok(Some(self.terminal_farkas_with::<Value>(orig_ray))),
            #[cfg(feature = "bigint")]
            || self.terminal_farkas_with::<Rational>(orig_ray),
        )
    }

    fn terminal_farkas_with<S: CertScalar>(
        &self,
        orig_ray: &[(LpRow, NonZeroCoeff)],
    ) -> Result<RawFarkas, Error> {
        let mut dual = IndexVec::try_constant(self.orig_row_count(), S::zero())?;
        for &(r, v) in orig_ray {
            *dual.get_mut(r).ok_or(Error::DimensionMismatch)? = S::from_i64(v.get());
        }
        self.apply_farkas_ops(&mut dual)?;
        Ok(RawFarkas {
            dual_ray: dual
                .iter()
                .filter(|(_, v)| !v.is_zero())
                .map(|(r, v)| (r, v.to_cert_value()))
                .collect(),
        })
    }

    pub(crate) fn postsolve_terminal_unbounded(
        &self,
        orig_base: &IndexVec<LpCol, Coeff>,
        col: LpCol,
        dir: Sign,
    ) -> Result<RawRay, Error> {
        value::escalate(
            || {
                Ok(Some(
                    self.terminal_unbounded_with::<Value>(orig_base, col, dir),
                ))
            },
            #[cfg(feature = "bigint")]
            || self.terminal_unbounded_with::<Rational>(orig_base, col, dir),
        )
    }

    fn terminal_unbounded_with<S: CertScalar>(
        &self,
        orig_base: &IndexVec<LpCol, Coeff>,
        col: LpCol,
        dir: Sign,
    ) -> Result<RawRay, Error> {
        let mut base = IndexVec::with_capacity(orig_base.len());
        for (_, &v) in orig_base.iter() {
            let _ = base.push(S::from_i64(v.get()))?;
        }
        let mut ray = IndexVec::try_constant(self.orig_var_count(), S::zero())?;
        *ray.get_mut(col).ok_or(Error::DimensionMismatch)? = S::from_i64(dir.as_i64());
        self.apply_unbounded_ops(&mut base, &mut ray)?;
        Ok(RawRay {
            base_point: Self::map_cert_vec(&base)?,
            ray: ray
                .iter()
                .filter(|(_, v)| !v.is_zero())
                .map(|(c, v)| (c, v.to_cert_value()))
                .collect(),
        })
    }
}

/// Dualized postsolve stack wrapping an inner dual-space [`PrimalPostsolve`] and the outermost
/// [`DualizedModel`] uncrush transform.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DualizedPostsolve {
    inner: PrimalPostsolve,
    dualized: DualizedModel,
}

impl DualizedPostsolve {
    /// Creates a dualized postsolve stack from an inner dual-space stack and its dual model.
    #[must_use]
    pub(crate) const fn new(inner: PrimalPostsolve, dualized: DualizedModel) -> Self {
        Self { inner, dualized }
    }

    /// Outermost dualization transform attached to this postsolve stack.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn dualized(&self) -> &DualizedModel {
        &self.dualized
    }

    /// Basis mapping in reduced-dual space.
    #[must_use]
    pub(crate) const fn basis_map(&self) -> &BasisMap {
        self.inner.basis_map()
    }

    /// Postsolves exact [`CertValue`] primal/dual vectors through dual presolve and uncrushes back
    /// to the original primal model.
    pub(crate) fn postsolve_cert_primal_dual(
        &self,
        red_primal: &IndexVec<LpCol, CertValue>,
        red_dual: &IndexVec<LpRow, CertValue>,
    ) -> Result<PrimalDualPair<CertValue>, Error> {
        let (dual_p, dual_d) = self
            .inner
            .postsolve_cert_primal_dual(red_primal, red_dual)?;
        DualizedModel::uncrush_primal_dual_with(
            self.dualized.orig_var_count(),
            self.dualized.orig_row_count(),
            &dual_p,
            &dual_d,
            |z| z.checked_neg().ok_or(Error::ExactOverflow),
        )
    }

    /// Postsolves a reduced dual unboundedness proof and uncrushes it into a sparse Farkas dual
    /// ray for the original primal model.
    pub(crate) fn postsolve_cert_unbounded_to_farkas(
        &self,
        red_base: &IndexVec<LpCol, CertValue>,
        red_ray: &[(LpCol, CertValue)],
    ) -> Result<Vec<(LpRow, CertValue)>, Error> {
        value::escalate(
            || {
                Ok(
                    match (value::narrow_vec(red_base)?, value::narrow_pairs(red_ray)) {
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
                    &value::lift_vec(red_base)?,
                    &value::lift_pairs(red_ray),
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
        let (_dual_base, dual_ray) = self.inner.postsolve_unbounded_ray(red_base, red_ray)?;
        self.dualized.uncrush_farkas(&dual_ray)
    }
}

/// Complete typed postsolve bundle mapping a reduced LP solution or ray back to the original
/// model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Postsolve {
    /// Primal-oriented presolve undo stack.
    Primal(PrimalPostsolve),
    /// Dual-oriented presolve undo stack with outermost dualization uncrush.
    Dualized(Box<DualizedPostsolve>),
}

impl Postsolve {
    /// Orientation derived directly from the active postsolve variant.
    #[must_use]
    pub(crate) const fn orientation(&self) -> Orientation {
        match self {
            Self::Primal(_) => Orientation::Primal,
            Self::Dualized(_) => Orientation::Dualized,
        }
    }

    /// Original-to-reduced basis mapping (in dual space when dualized).
    #[must_use]
    pub(crate) const fn basis_map(&self) -> &BasisMap {
        match self {
            Self::Primal(p) => p.basis_map(),
            Self::Dualized(d) => d.basis_map(),
        }
    }

    /// Postsolves exact [`CertValue`] primal and minimization-oriented dual vectors.
    pub(crate) fn postsolve_cert_primal_dual(
        &self,
        red_primal: &IndexVec<LpCol, CertValue>,
        red_dual: &IndexVec<LpRow, CertValue>,
    ) -> Result<PrimalDualPair<CertValue>, Error> {
        match self {
            Self::Primal(p) => p.postsolve_cert_primal_dual(red_primal, red_dual),
            Self::Dualized(d) => d.postsolve_cert_primal_dual(red_primal, red_dual),
        }
    }

    /// Postsolves a sparse [`CertValue`] Farkas dual ray for primal stacks, returning `Ok(None)`
    /// for dualized stacks.
    pub(crate) fn postsolve_cert_farkas(
        &self,
        red_ray: &[(LpRow, CertValue)],
    ) -> Result<Option<Vec<(LpRow, CertValue)>>, Error> {
        match self {
            Self::Primal(p) => p.postsolve_cert_farkas(red_ray).map(Some),
            Self::Dualized(_) => Ok(None),
        }
    }

    /// Postsolves an unbounded [`CertValue`] ray for primal stacks, returning `Ok(None)` for
    /// dualized stacks.
    pub(crate) fn postsolve_cert_unbounded_ray(
        &self,
        red_base: &IndexVec<LpCol, CertValue>,
        red_ray: &[(LpCol, CertValue)],
    ) -> Result<Option<UnboundedPair<CertValue>>, Error> {
        match self {
            Self::Primal(p) => p.postsolve_cert_unbounded_ray(red_base, red_ray).map(Some),
            Self::Dualized(_) => Ok(None),
        }
    }

    /// Postsolves a sparse [`CertValue`] dual-Farkas ray for primal stacks, returning `Ok(None)`
    /// for dualized stacks so callers fall back cleanly to an unpresolved solve.
    pub(crate) fn postsolve_cert_dual_farkas(
        &self,
        red_ray: &[(LpCol, CertValue)],
    ) -> Result<Option<Vec<(LpCol, CertValue)>>, Error> {
        match self {
            Self::Primal(p) => p.postsolve_cert_dual_farkas(red_ray).map(Some),
            Self::Dualized(_) => Ok(None),
        }
    }

    /// Postsolves a reduced dual unboundedness proof into a primal Farkas ray for dualized stacks,
    /// returning `Ok(None)` for primal stacks.
    pub(crate) fn postsolve_cert_unbounded_to_farkas(
        &self,
        red_base: &IndexVec<LpCol, CertValue>,
        red_ray: &[(LpCol, CertValue)],
    ) -> Result<Option<Vec<(LpRow, CertValue)>>, Error> {
        match self {
            Self::Primal(_) => Ok(None),
            Self::Dualized(d) => d
                .postsolve_cert_unbounded_to_farkas(red_base, red_ray)
                .map(Some),
        }
    }
}
