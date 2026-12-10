//! Adapter translating [`crate::lazy::LazyCallback`] implementations into
//! [`milp_core::space::lazy::LazyFamily`].

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use milp_core::problem::{column, constraint, scalar};
use milp_core::{domain, scale, space};
use milp_exact::number;

use crate::{lazy as public_lazy, model};

#[derive(Clone)]
pub(crate) struct AdapterSpec {
    pub(crate) id: space::lazy::Id,
    pub(crate) support_cols: Vec<column::Id>,
    pub(crate) owned_cols: Vec<column::Id>,
    pub(crate) allowed_cols: BTreeSet<column::Id>,
    pub(crate) callback: Arc<dyn public_lazy::LazyCallback>,
}

impl AdapterSpec {
    pub(crate) fn from_registered(reg: &model::RegisteredLazy) -> Self {
        let support_cols: Vec<column::Id> = reg
            .callback
            .support()
            .iter()
            .copied()
            .map(model::Var::to_column)
            .collect();
        let owned_cols: Vec<column::Id> = reg
            .callback
            .owned()
            .iter()
            .copied()
            .map(model::Var::to_column)
            .collect();
        let mut allowed_cols = BTreeSet::new();
        for &c in &support_cols {
            allowed_cols.insert(c);
        }
        for &c in &owned_cols {
            allowed_cols.insert(c);
        }

        Self {
            id: space::lazy::Id::new(reg.id),
            support_cols,
            owned_cols,
            allowed_cols,
            callback: Arc::clone(&reg.callback),
        }
    }
}

pub(crate) fn build_families(
    registered: &[model::RegisteredLazy],
    rescale: Option<Arc<scale::Rescale>>,
    fault: &Arc<Mutex<Option<String>>>,
    cancel: milp_core::clock::CancelToken,
) -> space::lazy::Families {
    let list: Vec<Arc<dyn space::lazy::LazyFamily + Send + Sync>> = registered
        .iter()
        .map(|reg| {
            let spec = AdapterSpec::from_registered(reg);
            let adapter: Arc<dyn space::lazy::LazyFamily + Send + Sync> = Arc::new(Adapter {
                spec,
                rescale: rescale.clone(),
                fault: Arc::clone(fault),
                cancel: cancel.clone(),
            });
            adapter
        })
        .collect();

    space::lazy::Families::new(list)
}

struct Adapter {
    spec: AdapterSpec,
    rescale: Option<Arc<scale::Rescale>>,
    fault: Arc<Mutex<Option<String>>>,
    cancel: milp_core::clock::CancelToken,
}

impl Adapter {
    fn record_fault(&self, message: impl Into<String>) {
        if let Ok(mut guard) = self.fault.lock()
            && guard.is_none()
        {
            *guard = Some(message.into());
        }
        self.cancel.cancel();
    }

    fn lower_cut(
        &self,
        cut: public_lazy::LazyCut,
        check_point: Option<&space::Point>,
    ) -> Result<constraint::LinearConstraint, &'static str> {
        let (terms, lower, upper) = cut.into_constraint().into_parts().map_err(
            |_| "lazy cut expression or bounds contained an invalid float or empty interval",
        )?;

        if terms.is_empty() {
            return Err("lazy cut has no terms");
        }
        for &(var, _) in &terms {
            let col = var.to_column();
            if !self.spec.allowed_cols.contains(&col) {
                return Err("lazy cut references a variable outside support() and owned()");
            }
        }

        let rat_terms: Vec<(column::Id, number::Rational)> = match self.rescale.as_deref() {
            None => terms
                .into_iter()
                .map(|(v, c)| (v.to_column(), c.into_number()))
                .collect(),
            Some(rs) => {
                let mut out = Vec::with_capacity(terms.len());
                for (v, c) in terms {
                    let col = v.to_column();
                    let col_scale = rs
                        .column_scales()
                        .get(col.slot())
                        .ok_or("lazy cut column scale missing")?;
                    let scaled = c
                        .into_number()
                        .checked_div(col_scale)
                        .ok_or("zero column scale while lowering lazy cut")?;
                    out.push((col, scaled));
                }
                out
            }
        };

        let cleared = scalar::clear_rational_linear(
            rat_terms,
            lower.map(crate::exact::Rational::into_number),
            upper.map(crate::exact::Rational::into_number),
        )
        .map_err(|_| "lazy cut coefficients or bounds exceeded exact solver limits")?;

        if cleared.terms.is_empty() {
            return Err("lazy cut simplified to zero non-zero terms");
        }

        if let Some(pt) = check_point {
            let mut activity = 0_i128;
            for &(col, coeff) in &cleared.terms {
                let x = pt
                    .value(col)
                    .ok_or("lazy cut variable missing in checked point")?;
                let prod = i128::from(coeff)
                    .checked_mul(i128::from(x))
                    .ok_or("lazy cut activity overflowed i128")?;
                activity = activity
                    .checked_add(prod)
                    .ok_or("lazy cut activity overflowed i128")?;
            }
            if range_holds(cleared.range, activity) {
                return Err("lazy cut returned from check() is not violated by candidate point");
            }
        }

        Ok(constraint::LinearConstraint::new(
            cleared.terms,
            cleared.range,
        ))
    }
}

impl space::lazy::LazyFamily for Adapter {
    fn id(&self) -> space::lazy::Id {
        self.spec.id
    }

    fn capabilities(&self) -> space::lazy::Capabilities {
        match self.spec.callback.capabilities() {
            public_lazy::Capabilities::IntegralOnly => space::lazy::Capabilities::IntegralOnly,
            public_lazy::Capabilities::Fractional => space::lazy::Capabilities::Fractional,
        }
    }

    fn support(&self) -> &[column::Id] {
        &self.spec.support_cols
    }

    fn owned(&self) -> &[column::Id] {
        &self.spec.owned_cols
    }

    fn check(&self, point: &space::Point, meter: &mut space::lazy::Meter) -> space::lazy::Verdict {
        meter.charge(1);
        let pub_pt = public_lazy::Point::from_raw(point.values().to_vec());
        match self.spec.callback.check(&pub_pt) {
            public_lazy::LazyVerdict::Accept => space::lazy::Verdict::Holds,
            public_lazy::LazyVerdict::Reject(cuts) => {
                if cuts.is_empty() {
                    self.record_fault("lazy callback rejected candidate without emitting any cuts");
                    return space::lazy::Verdict::Violated { rows: Vec::new() };
                }
                let mut rows = Vec::with_capacity(cuts.len());
                for cut in cuts {
                    match self.lower_cut(cut, Some(point)) {
                        Ok(row) => rows.push(row),
                        Err(reason) => {
                            self.record_fault(reason);
                            return space::lazy::Verdict::Violated { rows: Vec::new() };
                        }
                    }
                }
                space::lazy::Verdict::Violated { rows }
            }
        }
    }

    fn complete(
        &self,
        point: &space::Point,
        meter: &mut space::lazy::Meter,
    ) -> Option<space::Point> {
        meter.charge(1);
        let pub_pt = public_lazy::Point::from_raw(point.values().to_vec());
        let completed = self.spec.callback.complete(&pub_pt)?;
        let raw = completed.into_raw();
        if raw.len() != point.values().len() {
            return None;
        }

        Some(space::Point::new(raw))
    }

    fn separate(
        &self,
        point: &space::Relaxed,
        out: &mut Vec<constraint::LinearConstraint>,
        meter: &mut space::lazy::Meter,
    ) {
        meter.charge(1);
        let values: Vec<f64> = (0..point.width())
            .filter_map(|slot| u32::try_from(slot).ok().map(column::Id::new))
            .map(|col| point.value(col).unwrap_or(0.0))
            .collect();
        let pub_relaxed = public_lazy::RelaxedPoint::from_raw(values);
        let cuts = self.spec.callback.separate(&pub_relaxed);
        for cut in cuts {
            match self.lower_cut(cut, None) {
                Ok(row) => out.push(row),
                Err(reason) => {
                    self.record_fault(reason);
                    return;
                }
            }
        }
    }

    fn locks(&self, column: column::Id) -> Option<space::lazy::Locks> {
        let var = model::Var::from_column(column);
        let locks = self.spec.callback.locks(var)?;

        Some(space::lazy::Locks::new(locks.down(), locks.up()))
    }

    fn is_equivariant(&self) -> bool {
        self.spec.callback.is_equivariant()
    }
}

fn range_holds(range: domain::Range, activity: i128) -> bool {
    let (lo_opt, hi_opt) = range.bounds();
    if let Some(lo) = lo_opt
        && activity < i128::from(lo)
    {
        return false;
    }
    if let Some(hi) = hi_opt
        && activity > i128::from(hi)
    {
        return false;
    }

    true
}
