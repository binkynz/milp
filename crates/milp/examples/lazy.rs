//! Exact, deterministic lazy constraint callback (`LazyFamily`) with zero-allocation
//! `evaluate_owned` support.

use milp::{lazy, model, options, solve};

struct ActivationCharge {
    open_vars: Vec<model::Var>,
    charge_var: model::Var,
}

impl lazy::LazyFamily for ActivationCharge {
    fn support(&self) -> &[model::Var] {
        &self.open_vars
    }

    fn owned(&self) -> &[model::Var] {
        std::slice::from_ref(&self.charge_var)
    }

    fn evaluate_owned(&self, support_vals: &[i64], owned_out: &mut [i64]) -> lazy::LazyEvaluated {
        let Some(slot) = owned_out.first_mut() else {
            return lazy::LazyEvaluated::Unsupported;
        };
        let count: i64 = support_vals
            .iter()
            .copied()
            .fold(0_i64, i64::saturating_add);
        *slot = if count == 0 {
            0
        } else {
            10_i64.saturating_add(4_i64.saturating_mul(count))
        };
        lazy::LazyEvaluated::Evaluated
    }

    fn check(&self, point: &lazy::Point) -> lazy::LazyVerdict {
        let active: Vec<model::Var> = self
            .open_vars
            .iter()
            .copied()
            .filter(|&v| point.int_value(v) == Some(1))
            .collect();
        let count = i64::try_from(active.len()).unwrap_or(0);
        let required = if count == 0 {
            0
        } else {
            10_i64.saturating_add(4_i64.saturating_mul(count))
        };
        let current = point.int_value(self.charge_var).unwrap_or(0);
        if current >= required {
            lazy::LazyVerdict::Accept
        } else {
            let mut terms: Vec<(model::Var, i64)> =
                active.iter().map(|&v| (v, -required)).collect();
            terms.push((self.charge_var, 1));
            let rhs = required.saturating_mul(1_i64.saturating_sub(count));
            lazy::LazyVerdict::Reject(vec![lazy::LazyCut::ge(terms, rhs)])
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut b = model::Builder::new();
    let (a, c) = (b.add_binary()?, b.add_binary()?);
    let charge = b.add_integer(0, 100)?;
    b.add_ge([(a, 1), (c, 1)], 1)?;
    b.set_objective(model::Sense::Minimize, [(a, 20), (c, 25), (charge, 1)])?;
    b.add_lazy_family(ActivationCharge {
        open_vars: vec![a, c],
        charge_var: charge,
    })?;

    let out = b.build()?.solve(&options::Options::default())?;
    if out.status() == solve::Status::Optimal
        && let Some(obj) = out.objective()
    {
        println!("lazy optimal = {obj}");
    }

    Ok(())
}
