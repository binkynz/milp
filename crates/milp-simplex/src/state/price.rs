//! Duals and reduced costs recomputed from scratch.
//!
//! The dual step lists the nonbasics it leaves beyond the dual tolerance through a pivot-row entry too small to be a ratio-test candidate; the list is kept to those still beyond after the pivot and cleared when d is recomputed, so a carried acceptance or a verified start recomputes d before trusting it.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.

mod load;
mod step;

use milp_core::index::{self, Key as _};

use crate::state::{domain, partition};
use crate::{counter, session, slot};
// Row duals y and reduced costs d, both under the working costs. An entry of a pivot row below
// the pivot tolerance is no ratio-test candidate, yet the dual step still moves its d_j, by as much
// as the step times the entry: such a nonbasic can end beyond the dual tolerance with nothing
// bounding it. Those are listed until d is next recomputed, so that what trusts the carried d
// (a carried acceptance, a verified start) knows to recompute it first.
#[derive(Debug, PartialEq)]
pub(crate) struct Price {
    y: index::Vec<slot::Row, f64>,
    d: index::Vec<slot::Var, f64>,
    crossed: Vec<slot::Var>,
}

impl Price {
    // The entries a copy of the prices writes: y, d and the crossed list.
    pub(crate) fn footprint(&self) -> u64 {
        counter::copied([self.y.len(), self.d.len(), self.crossed.len()])
    }

    pub(crate) fn new(rows: u32, vars: u32) -> Price {
        let mut y = index::Vec::new();
        y.fill(rows, 0.0);
        let mut d = index::Vec::new();
        d.fill(vars, 0.0);

        Price {
            y,
            d,
            crossed: Vec::new(),
        }
    }

    // A new row whose logical is basic: B⁻ᵀ keeps every old dual and gives the row 0, and the
    // basic logical's d is 0.
    pub(crate) fn append(&mut self) {
        self.y.push(0.0);
        self.d.push(0.0);
    }

    // y and d under costs multiplied by `factor`, a power of two, so exactly.
    pub(crate) fn scale(&mut self, factor: f64) -> counter::Pass {
        for y in self.y.values_mut() {
            *y *= factor;
        }
        for d in self.d.values_mut() {
            *d *= factor;
        }
        counter::Pass::over(u64::from(self.y.count()).saturating_add(u64::from(self.d.count())))
    }

    pub(crate) fn y(&self) -> &index::Vec<slot::Row, f64> {
        &self.y
    }

    pub(crate) fn dual(&self, row: slot::Row) -> Option<f64> {
        self.y.get(row).copied()
    }

    pub(crate) fn reduced_slice(&self) -> &[f64] {
        self.d.values()
    }

    pub(crate) fn reduced(&self, var: slot::Var) -> Result<f64, session::InvariantError> {
        self.d.get(var).copied().ok_or(session::InvariantError {
            at: &"price::reduced",
        })
    }

    pub(crate) fn set_reduced(
        &mut self,
        var: slot::Var,
        value: f64,
    ) -> Result<(), session::InvariantError> {
        *self.d.get_mut(var).ok_or(session::InvariantError {
            at: &"price::set_reduced",
        })? = value;
        Ok(())
    }

    pub(crate) fn copy_duals_from_slice(
        &mut self,
        values: &[f64],
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"price::copy_duals_from_slice",
        };
        let dst = self.y.values_mut();
        if values.len() < dst.len() {
            return Err(missing);
        }
        if let Some(src) = values.get(..dst.len()) {
            dst.copy_from_slice(src);
        }
        Ok(())
    }

    pub(crate) fn add_reduced(
        &mut self,
        var: slot::Var,
        delta: f64,
    ) -> Result<(), session::InvariantError> {
        *self.d.get_mut(var).ok_or(session::InvariantError {
            at: &"price::add_reduced",
        })? += delta;
        Ok(())
    }

    pub(crate) fn add_dual(
        &mut self,
        row: slot::Row,
        delta: f64,
    ) -> Result<(), session::InvariantError> {
        *self.y.get_mut(row).ok_or(session::InvariantError {
            at: &"price::add_dual",
        })? += delta;
        Ok(())
    }

    // True when d_j is on the side its nonbasic bound cannot accept, by any amount.
    pub(crate) fn wrong_signed(
        &self,
        var: slot::Var,
        partition: &partition::Partition,
    ) -> Result<bool, session::InvariantError> {
        let d = self.reduced(var)?;

        Ok(match partition.status(var)? {
            partition::Status::Lower => d < 0.0,
            partition::Status::Upper => d > 0.0,
            partition::Status::Basic(_) => false,
        })
    }

    // After a pivot's flips, shifts and exchange: keeps listed only the variables still non-fixed
    // nonbasics beyond the tolerance. A flipped candidate is then read on its new side and a
    // shifted one at zero, so only an entry the ratio test passed over stays listed.
    pub(crate) fn settle(
        &mut self,
        partition: &partition::Partition,
        domain: &domain::Domain,
        tolerance: f64,
    ) -> Result<(), session::InvariantError> {
        if self.crossed.is_empty() {
            return Ok(());
        }
        // A long step flips many candidates, each listed on its old side until here, so the list
        // is filtered once rather than searched at each push.
        let mut listed = std::mem::take(&mut self.crossed);
        let mut read = Ok(());
        listed.retain(
            |&var| match self.beyond(var, partition, domain, tolerance) {
                Ok(beyond) => beyond,
                Err(error) => {
                    read = Err(error);
                    false
                }
            },
        );
        listed.sort_unstable();
        listed.dedup();
        self.crossed = listed;
        read
    }

    // Whether a listed variable is still a non-fixed nonbasic beyond the tolerance: d may then
    // not be trusted as carried.
    pub(crate) fn crossed(
        &self,
        partition: &partition::Partition,
        domain: &domain::Domain,
        tolerance: f64,
    ) -> Result<bool, session::InvariantError> {
        for &var in &self.crossed {
            if self.beyond(var, partition, domain, tolerance)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    // Every non-fixed nonbasic's d_j has the sign its bound needs, within the tolerance; a solve
    // never pivots from anything else. A listed variable is left to whatever recomputes d: a
    // solve's spread may change while one is still beyond, and nothing trusts it as carried.
    pub(crate) fn ensure_feasible(
        &self,
        partition: &partition::Partition,
        domain: &domain::Domain,
        tolerance: f64,
    ) -> Result<counter::Pass, session::InvariantError> {
        const CHUNK: usize = 16;
        let vars = partition.vars();
        // Few are ever wrong-signed, so a chunk is first tested whole: a side is +1 at the lower
        // bound, -1 at the upper and 0 for a basic.
        let suspects = (0..vars).step_by(CHUNK).filter(|&start| {
            let from = start as usize;
            let chunk = from..from.saturating_add(CHUNK).min(vars as usize);
            let sides = partition.side_slice().get(chunk.clone());
            let reduced = self.d.values().get(chunk);
            sides.zip(reduced).is_none_or(|(sides, reduced)| {
                sides.iter().zip(reduced).fold(false, |wrong, (&side, &d)| {
                    wrong | (f64::from(side) * d < -tolerance)
                })
            })
        });
        for slot in suspects.flat_map(|start| (start..vars).take(CHUNK)) {
            let var = slot::Var::from_slot(slot);
            if self.beyond(var, partition, domain, tolerance)? && !self.crossed.contains(&var) {
                return Err(session::InvariantError {
                    at: &"price::ensure_feasible",
                });
            }
        }
        Ok(counter::Pass::over(u64::from(partition.vars())))
    }

    // A non-fixed nonbasic whose d_j is on the side its bound cannot accept, beyond the tolerance.
    fn beyond(
        &self,
        var: slot::Var,
        partition: &partition::Partition,
        domain: &domain::Domain,
        tolerance: f64,
    ) -> Result<bool, session::InvariantError> {
        let infeasible = match partition.status(var)? {
            partition::Status::Lower => self.reduced(var)? < -tolerance,
            partition::Status::Upper => self.reduced(var)? > tolerance,
            partition::Status::Basic(_) => false,
        };
        Ok(infeasible && !domain.fixed(var)?)
    }
}

// Field by field, so that copying into an existing value reuses its buffers.
impl Clone for Price {
    fn clone(&self) -> Price {
        Price {
            y: self.y.clone(),
            d: self.d.clone(),
            crossed: self.crossed.clone(),
        }
    }

    fn clone_from(&mut self, source: &Price) {
        self.y.clone_from(&source.y);
        self.d.clone_from(&source.d);
        self.crossed.clone_from(&source.crossed);
    }
}

#[cfg(test)]
mod tests {
    use crate::{session, slot};

    impl super::Price {
        pub(crate) fn set_dual(
            &mut self,
            row: slot::Row,
            value: f64,
        ) -> Result<(), session::InvariantError> {
            *self.y.get_mut(row).ok_or(session::InvariantError {
                at: &"price::set_dual",
            })? = value;
            Ok(())
        }
    }
}
