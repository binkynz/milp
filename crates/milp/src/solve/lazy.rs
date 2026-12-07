//! Adapter mapping [`crate::lazy::LazyFamily`] implementations onto
//! [`milp_core::space::lazy::LazyFamily`].

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use milp_core::model::{column, row};
use milp_core::space::{lazy as core_lazy, point};
use milp_core::{clock, domain, scale};

use crate::{lazy as public_lazy, model};

#[derive(Clone)]
pub(crate) struct FamilySpec {
    id: core_lazy::Id,
    support_cols: Vec<column::Id>,
    owned_cols: Vec<column::Id>,
    allowed_cols: BTreeSet<column::Id>,
    family: Arc<dyn public_lazy::LazyFamily>,
}

impl FamilySpec {
    pub(crate) fn new(id: core_lazy::Id, family: Arc<dyn public_lazy::LazyFamily>) -> Self {
        let support_cols: Vec<column::Id> =
            family.support().iter().map(|v| v.to_column()).collect();
        let owned_cols: Vec<column::Id> = family.owned().iter().map(|v| v.to_column()).collect();
        let mut allowed_cols = BTreeSet::new();
        for &col in &support_cols {
            allowed_cols.insert(col);
        }
        for &col in &owned_cols {
            allowed_cols.insert(col);
        }

        Self {
            id,
            support_cols,
            owned_cols,
            allowed_cols,
            family,
        }
    }

    pub(crate) fn build_families(
        specs: &[Self],
        rescale: Option<Arc<scale::Rescale>>,
        fault: &Arc<Mutex<Option<&'static str>>>,
        cancel: &clock::CancelToken,
    ) -> core_lazy::Families {
        let adapters: Vec<Arc<dyn core_lazy::LazyFamily + Send + Sync>> = specs
            .iter()
            .map(|spec| {
                let adapter: Arc<dyn core_lazy::LazyFamily + Send + Sync> = Arc::new(Adapter {
                    spec: spec.clone(),
                    rescale: rescale.clone(),
                    fault: Arc::clone(fault),
                    cancel: cancel.clone(),
                });
                adapter
            })
            .collect();

        core_lazy::Families::new(adapters)
    }
}

struct Adapter {
    spec: FamilySpec,
    rescale: Option<Arc<scale::Rescale>>,
    fault: Arc<Mutex<Option<&'static str>>>,
    cancel: clock::CancelToken,
}

impl Adapter {
    fn record_fault(&self, reason: &'static str) {
        if let Ok(mut guard) = self.fault.lock()
            && guard.is_none()
        {
            *guard = Some(reason);
        }
        self.cancel.cancel();
    }

    fn validate_and_lower_cut(
        &self,
        cut: &public_lazy::LazyCut,
        tag_id: u32,
        check_point: Option<&point::Point>,
    ) -> Result<row::Row, &'static str> {
        if cut.terms().is_empty() {
            return Err("lazy cut has no terms");
        }
        let summed = row::Sum::new(
            cut.terms()
                .iter()
                .map(|&(v, c)| (v.to_column(), i128::from(c))),
        )
        .ok_or("lazy cut terms overflowed i64")?;
        if summed.terms().is_empty() {
            return Err("lazy cut collapsed to zero non-zero terms");
        }
        for &(col, coeff) in summed.terms() {
            if !self.spec.allowed_cols.contains(&col) {
                return Err("lazy cut references a variable outside support() and owned()");
            }
            if coeff.unsigned_abs() > row::Row::COEFFICIENT_LIMIT.unsigned_abs() {
                return Err("lazy cut coefficient exceeds domain limit");
            }
        }
        let domain_range = cut.range().to_domain().ok_or("lazy cut has empty range")?;

        if let Some(pt) = check_point {
            let mut activity = 0_i128;
            for &(col, coeff) in summed.terms() {
                let val = pt
                    .value(col)
                    .ok_or("lazy cut variable missing in checked point")?;
                let prod = i128::from(coeff)
                    .checked_mul(i128::from(val))
                    .ok_or("lazy cut activity overflowed i128")?;
                activity = activity
                    .checked_add(prod)
                    .ok_or("lazy cut activity overflowed i128")?;
            }
            if range_holds(domain_range, activity) {
                return Err("lazy cut returned by check() is not violated by the checked point");
            }
        }

        let tag = row::Tag::new(tag_id);
        Ok(row::Row::from_domain(
            summed.into_terms(),
            domain_range,
            row::Origin::Model(tag),
        ))
    }
}

impl core_lazy::LazyFamily for Adapter {
    fn id(&self) -> core_lazy::Id {
        self.spec.id
    }

    fn capabilities(&self) -> core_lazy::Capabilities {
        match self.spec.family.capabilities() {
            public_lazy::Capabilities::Fractional => core_lazy::Capabilities::Fractional,
            public_lazy::Capabilities::IntegralOnly => core_lazy::Capabilities::IntegralOnly,
        }
    }

    fn support(&self) -> &[column::Id] {
        &self.spec.support_cols
    }

    fn owned(&self) -> &[column::Id] {
        &self.spec.owned_cols
    }

    fn check(&self, pt: &point::Point, meter: &mut core_lazy::Meter) -> core_lazy::Verdict {
        meter.charge(1);
        let public_pt = public_lazy::Point::from_raw(pt.values().to_vec());
        match self.spec.family.check(&public_pt) {
            public_lazy::LazyVerdict::Accept => core_lazy::Verdict::Holds,
            public_lazy::LazyVerdict::Reject(cuts) => {
                if cuts.is_empty() {
                    self.record_fault("lazy family rejected candidate without returning any cut");
                    return core_lazy::Verdict::Violated { rows: Vec::new() };
                }
                let mut rows = Vec::with_capacity(cuts.len());
                for (offset, cut) in cuts.iter().enumerate() {
                    let tag = u32::try_from(offset).unwrap_or(u32::MAX);
                    match self.validate_and_lower_cut(cut, tag, Some(pt)) {
                        Ok(row) => rows.push(row),
                        Err(reason) => {
                            self.record_fault(reason);
                            return core_lazy::Verdict::Violated { rows: Vec::new() };
                        }
                    }
                }
                core_lazy::Verdict::Violated { rows }
            }
        }
    }

    fn complete(&self, pt: &point::Point, meter: &mut core_lazy::Meter) -> Option<point::Point> {
        meter.charge(1);
        let public_pt = public_lazy::Point::from_raw(pt.values().to_vec());
        let completed = self.spec.family.complete(&public_pt)?;
        if completed.as_raw().len() != pt.values().len() {
            return None;
        }

        Some(point::Point::new(completed.as_raw().to_vec()))
    }

    fn evaluate_owned(
        &self,
        values: &[i64],
        out: &mut [i64],
        meter: &mut core_lazy::Meter,
    ) -> core_lazy::Evaluated {
        if out.len() != self.spec.owned_cols.len()
            || self
                .spec
                .owned_cols
                .iter()
                .any(|col| col.slot() >= values.len())
            || self
                .spec
                .support_cols
                .iter()
                .any(|col| col.slot() >= values.len())
        {
            return core_lazy::Evaluated::Mismatch;
        }

        let mut support_vals = Vec::with_capacity(self.spec.support_cols.len());
        for col in &self.spec.support_cols {
            let Some(&val) = values.get(col.slot()) else {
                return core_lazy::Evaluated::Mismatch;
            };
            support_vals.push(val);
        }

        meter.charge(1);
        match self.spec.family.evaluate_owned(&support_vals, out) {
            public_lazy::LazyEvaluated::Evaluated => core_lazy::Evaluated::Counted,
            public_lazy::LazyEvaluated::Infeasible => core_lazy::Evaluated::Refused,
            public_lazy::LazyEvaluated::Unsupported => {
                let pt = point::Point::new(values.to_vec());
                let Some(completed) = self.complete(&pt, meter) else {
                    return core_lazy::Evaluated::Refused;
                };
                for (dst, &col) in out.iter_mut().zip(&self.spec.owned_cols) {
                    let Some(val) = completed.value(col) else {
                        return core_lazy::Evaluated::Mismatch;
                    };
                    *dst = val;
                }
                core_lazy::Evaluated::Counted
            }
        }
    }

    fn separate(&self, pt: &point::Relaxed, out: &mut Vec<row::Row>, meter: &mut core_lazy::Meter) {
        meter.charge(1);
        let mut vals = Vec::with_capacity(pt.width());
        for idx in 0..pt.width() {
            let Some(raw_idx) = u32::try_from(idx).ok() else {
                break;
            };
            let mut val = pt.value(column::Id::new(raw_idx)).unwrap_or(0.0);
            if let Some(col_scale) = self
                .rescale
                .as_ref()
                .and_then(|rs| rs.column_scales().get(idx))
                && col_scale.as_ratio_i128() != Some((1, 1))
                && !col_scale.is_zero()
            {
                val /= col_scale.to_f64_lossy();
            }
            vals.push(val);
        }
        let public_pt = public_lazy::RelaxedPoint::from_raw(vals);
        let mut cuts = Vec::new();
        self.spec.family.separate(&public_pt, &mut cuts);
        for (offset, cut) in cuts.iter().enumerate() {
            let tag = u32::try_from(offset).unwrap_or(u32::MAX);
            match self.validate_and_lower_cut(cut, tag, None) {
                Ok(row) => out.push(row),
                Err(reason) => {
                    self.record_fault(reason);
                    return;
                }
            }
        }
    }

    fn locks(&self, col: column::Id) -> Option<core_lazy::Locks> {
        if !self.spec.allowed_cols.contains(&col) {
            return Some(core_lazy::Locks::new(0, 0));
        }
        self.spec
            .family
            .locks(model::Var::from_column(col))
            .map(|l| core_lazy::Locks::new(l.down(), l.up()))
    }
}

fn range_holds(range: domain::Range, activity: i128) -> bool {
    match range {
        domain::Range::Equal(rhs) => activity == i128::from(rhs),
        domain::Range::AtLeast(lo) => activity >= i128::from(lo),
        domain::Range::AtMost(hi) => activity <= i128::from(hi),
        domain::Range::Between(b) => {
            activity >= i128::from(b.lower()) && activity <= i128::from(b.upper())
        }
    }
}
