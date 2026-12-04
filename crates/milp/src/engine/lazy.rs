//! Adapter bridging caller `LazyFamily` callbacks to `milp_core::space::lazy::LazyFamily` with
//! fail-closed cut validation and zero-allocation `evaluate_owned` forwarding.

use std::collections::BTreeSet;
use std::sync::{Arc, OnceLock};

use milp_core::control::{tally, work};
use milp_core::model::{column, row};
use milp_core::space::{lazy as core_lazy, point};
use milp_simplex::row as engine_row;

use crate::lazy;

#[derive(Clone)]
pub(crate) struct FamilySpec {
    id: core_lazy::Id,
    family: Arc<dyn lazy::LazyFamily>,
}

impl FamilySpec {
    pub(crate) fn new(id: core_lazy::Id, family: Arc<dyn lazy::LazyFamily>) -> Self {
        Self { id, family }
    }

    pub(crate) fn to_adapter(
        &self,
        fault: LazyFault,
    ) -> Arc<dyn core_lazy::LazyFamily + Send + Sync> {
        let support: Vec<column::Id> = self
            .family
            .support()
            .iter()
            .map(|v| v.to_column())
            .collect();
        let owned: Vec<column::Id> = self.family.owned().iter().map(|v| v.to_column()).collect();
        let allowed: BTreeSet<column::Id> = support.iter().chain(owned.iter()).copied().collect();

        Arc::new(Adapter {
            schema: FamilySchema {
                id: self.id,
                support,
                owned,
                allowed,
            },
            inner: Arc::clone(&self.family),
            fault,
        })
    }
}

#[derive(Clone, Default)]
pub(crate) struct LazyFault {
    reason: Arc<OnceLock<&'static str>>,
}

impl LazyFault {
    pub(crate) fn record(&self, reason: &'static str) {
        let _ = self.reason.set(reason);
    }

    pub(crate) fn reason(&self) -> Option<&'static str> {
        self.reason.get().copied()
    }

    pub(crate) fn tripped(&self) -> bool {
        self.reason.get().is_some()
    }
}

struct FamilySchema {
    id: core_lazy::Id,
    support: Vec<column::Id>,
    owned: Vec<column::Id>,
    allowed: BTreeSet<column::Id>,
}

struct Adapter {
    schema: FamilySchema,
    inner: Arc<dyn lazy::LazyFamily>,
    fault: LazyFault,
}

impl Adapter {
    fn convert_cut(
        &self,
        cut: &lazy::LazyCut,
        check_point: Option<&point::Point>,
    ) -> Result<row::Row, &'static str> {
        let mut raw = Vec::with_capacity(cut.terms().len());
        for &(var, coeff) in cut.terms() {
            let col = var.to_column();
            if !self.schema.allowed.contains(&col) {
                return Err("lazy cut referenced a variable outside support() U owned()");
            }
            raw.push((col, i128::from(coeff)));
        }
        let summed =
            row::Sum::new(raw).ok_or("lazy cut coefficients overflowed exact arithmetic")?;
        if summed.terms().is_empty() {
            return Err("lazy cut has no non-zero terms");
        }
        let range = cut
            .range()
            .to_engine()
            .ok_or("lazy cut range is invalid or unbounded on both sides")?;
        if let Some(pt) = check_point {
            let mut activity: i128 = 0;
            for &(col, coeff) in summed.terms() {
                let val = pt
                    .value(col)
                    .ok_or("lazy cut variable missing from candidate point")?;
                let term = i128::from(coeff)
                    .checked_mul(i128::from(val))
                    .ok_or("lazy cut activity overflowed i128")?;
                activity = activity
                    .checked_add(term)
                    .ok_or("lazy cut activity overflowed i128")?;
            }
            let satisfied = match range {
                engine_row::Range::Equal(v) => activity == i128::from(v),
                engine_row::Range::AtLeast(v) => activity >= i128::from(v),
                engine_row::Range::AtMost(v) => activity <= i128::from(v),
                engine_row::Range::Between(b) => {
                    activity >= i128::from(b.lower()) && activity <= i128::from(b.upper())
                }
            };
            if satisfied {
                return Err("lazy cut returned by check() is not violated by the candidate point");
            }
        }

        Ok(row::Row::new(
            summed.into_terms(),
            range,
            row::Origin::Model(row::Tag::new(self.schema.id.get())),
        ))
    }

    fn meter_entries(meter: &mut work::Meter, count: usize) {
        let entries = u64::try_from(count).unwrap_or(u64::MAX);
        if entries > 0 {
            meter.charge(work::Units::new(0), tally::Tally::read(entries));
        }
    }
}

impl core_lazy::LazyFamily for Adapter {
    fn id(&self) -> core_lazy::Id {
        self.schema.id
    }

    fn capabilities(&self) -> core_lazy::Capabilities {
        core_lazy::Capabilities::IntegralOnly
    }

    fn support(&self) -> &[column::Id] {
        &self.schema.support
    }

    fn owned(&self) -> &[column::Id] {
        &self.schema.owned
    }

    fn check(&self, pt: &point::Point, meter: &mut work::Meter) -> core_lazy::Verdict {
        Self::meter_entries(
            meter,
            self.schema
                .support
                .len()
                .saturating_add(self.schema.owned.len()),
        );
        if self.fault.tripped() {
            return core_lazy::Verdict::Violated { rows: Vec::new() };
        }
        let facade_pt = lazy::Point::from_raw(pt.values().to_vec());
        match self.inner.check(&facade_pt) {
            lazy::LazyVerdict::Accept => core_lazy::Verdict::Holds,
            lazy::LazyVerdict::Reject(cuts) => {
                if cuts.is_empty() {
                    self.fault
                        .record("check() returned LazyVerdict::Reject with an empty cut list");
                    return core_lazy::Verdict::Violated { rows: Vec::new() };
                }
                let mut rows = Vec::with_capacity(cuts.len());
                let mut nz = 0_usize;
                for cut in &cuts {
                    match self.convert_cut(cut, Some(pt)) {
                        Ok(r) => {
                            nz = nz.saturating_add(r.terms().len());
                            rows.push(r);
                        }
                        Err(reason) => {
                            self.fault.record(reason);
                            return core_lazy::Verdict::Violated { rows: Vec::new() };
                        }
                    }
                }
                Self::meter_entries(meter, nz);
                core_lazy::Verdict::Violated { rows }
            }
        }
    }

    fn complete(&self, pt: &point::Point, meter: &mut work::Meter) -> Option<point::Point> {
        Self::meter_entries(
            meter,
            self.schema
                .support
                .len()
                .saturating_add(self.schema.owned.len()),
        );
        if self.fault.tripped() {
            return None;
        }
        let facade_pt = lazy::Point::from_raw(pt.values().to_vec());
        let completed = self.inner.complete(&facade_pt)?;
        if completed.as_raw().len() != pt.values().len() {
            return None;
        }

        Some(point::Point::new(completed.as_raw().to_vec()))
    }

    fn evaluate_owned(
        &self,
        values: &[i64],
        out: &mut [i64],
        meter: &mut work::Meter,
    ) -> core_lazy::Evaluated {
        if out.len() != self.schema.owned.len()
            || self.schema.owned.iter().any(|c| c.slot() >= values.len())
            || self.schema.support.iter().any(|c| c.slot() >= values.len())
        {
            return core_lazy::Evaluated::Mismatch;
        }
        Self::meter_entries(
            meter,
            self.schema
                .support
                .len()
                .saturating_add(self.schema.owned.len()),
        );
        if self.fault.tripped() {
            return core_lazy::Evaluated::Refused;
        }
        let result = if self.schema.support.len() <= 64 {
            let mut stack = [0_i64; 64];
            for (dst, &col) in stack.iter_mut().zip(&self.schema.support) {
                if let Some(&v) = values.get(col.slot()) {
                    *dst = v;
                }
            }
            let Some(slice) = stack.get(..self.schema.support.len()) else {
                return core_lazy::Evaluated::Mismatch;
            };
            self.inner.evaluate_owned(slice, out)
        } else {
            let mut heap = Vec::with_capacity(self.schema.support.len());
            for &col in &self.schema.support {
                let Some(&v) = values.get(col.slot()) else {
                    return core_lazy::Evaluated::Mismatch;
                };
                heap.push(v);
            }
            self.inner.evaluate_owned(&heap, out)
        };

        match result {
            lazy::LazyEvaluated::Evaluated => core_lazy::Evaluated::Counted,
            lazy::LazyEvaluated::Infeasible => core_lazy::Evaluated::Refused,
            lazy::LazyEvaluated::Unsupported => {
                let pt = point::Point::new(values.to_vec());
                let Some(completed) = self.complete(&pt, meter) else {
                    return core_lazy::Evaluated::Refused;
                };
                for (dst, &col) in out.iter_mut().zip(&self.schema.owned) {
                    let Some(val) = completed.value(col) else {
                        return core_lazy::Evaluated::Mismatch;
                    };
                    *dst = val;
                }
                core_lazy::Evaluated::Counted
            }
        }
    }

    fn separate(&self, pt: &point::Relaxed, out: &mut Vec<row::Row>, meter: &mut work::Meter) {
        Self::meter_entries(meter, self.schema.support.len());
        if self.fault.tripped() {
            return;
        }
        let values: Vec<f64> = (0..pt.width())
            .map(|slot| {
                u32::try_from(slot)
                    .ok()
                    .and_then(|s| pt.value(column::Id::new(s)))
                    .unwrap_or(0.0)
            })
            .collect();
        let rp = lazy::RelaxedPoint::from_raw(values);
        let mut cuts = Vec::new();
        self.inner.separate(&rp, &mut cuts);
        let mut validated = Vec::with_capacity(cuts.len());
        let mut nz = 0_usize;
        for cut in &cuts {
            match self.convert_cut(cut, None) {
                Ok(r) => {
                    nz = nz.saturating_add(r.terms().len());
                    validated.push(r);
                }
                Err(reason) => {
                    self.fault.record(reason);
                    return;
                }
            }
        }
        out.extend(validated);
        Self::meter_entries(meter, nz);
    }

    fn locks(&self, _col: column::Id) -> Option<core_lazy::Locks> {
        None
    }
}
