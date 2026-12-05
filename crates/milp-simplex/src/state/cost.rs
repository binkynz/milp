//! True, perturbed and shifted working costs (cost shifting).
//!
//! Restore touches only altered variables; `Support` sums the working objective only over variables whose working cost may be nonzero (path-identical).
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
//! - Philip E. Gill, Walter Murray, Michael A. Saunders, Margaret H. Wright (1989). A practical anti-cycling procedure for linearly constrained optimization. Mathematical Programming 45(1-3):437-474.

use crate::index::Key as _;
use crate::{counter, index, invariant, model, objective, scale};

// The active objective's true costs in its scaled units, and the working costs the iterations
// price with: true costs plus the perturbation plus the shifts, kept equal to their sum. The
// variables whose working cost moved off the true one are listed, so restoring touches only them,
// and the support holds every variable whose working cost may be nonzero.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Costs {
    base: index::Vec<index::Var, f64>,
    perturbation: index::Vec<index::Var, f64>,
    shift: index::Vec<index::Var, f64>,
    working: index::Vec<index::Var, f64>,
    altered: Vec<index::Var>,
    listed: index::Vec<index::Var, Listed>,
    support: Support,
    objective: objective::Id,
    // The exponent the active objective is scaled by now, and the one its activation chose.
    exponent: i32,
    activated: i32,
}

// The variables whose working cost may be nonzero, one bit each in variable order: every one
// with a true cost, and every one the perturbation or a shift has moved since. Every other
// working cost is zero, so a sum over the working costs that visits only these, in order, leaves
// out zero terms alone.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Support {
    words: Vec<u64>,
}

impl Costs {
    pub(crate) fn new(vars: u32) -> Costs {
        let mut zeros = index::Vec::new();
        zeros.fill(vars, 0.0);
        let mut listed = index::Vec::new();
        listed.fill(vars, Listed::No);

        Costs {
            base: zeros.clone(),
            perturbation: zeros.clone(),
            shift: zeros.clone(),
            working: zeros,
            altered: Vec::new(),
            listed,
            support: Support::new(vars),
            objective: objective::Id::new(0),
            exponent: 0,
            activated: 0,
        }
    }

    // A new row's logical, which costs nothing in every objective.
    pub(crate) fn append(&mut self) {
        self.base.push(0.0);
        self.perturbation.push(0.0);
        self.shift.push(0.0);
        self.working.push(0.0);
        self.listed.push(Listed::No);
        self.support.append(self.working.count());
    }

    pub(crate) fn activate(
        &mut self,
        model: &model::Model,
        scaling: &scale::Scaling,
        objective: objective::Id,
    ) -> bool {
        let Some(costs) = model.objective(objective) else {
            return false;
        };
        let exponent = scaling.objective_exponent(costs);
        let factor = scale::Scaling::power(-exponent);

        self.base.values_mut().fill(0.0);
        for &(var, cost) in costs {
            if let Some(slot) = self.base.get_mut(var) {
                *slot = cost as f64 * factor * scaling.column_factor(var);
            }
        }
        self.support.rebuild(self.base.values());
        self.objective = objective;
        self.exponent = exponent;
        self.activated = exponent;
        self.perturbation.values_mut().fill(0.0);
        self.shift.values_mut().fill(0.0);
        self.working
            .values_mut()
            .copy_from_slice(self.base.values());
        self.listed.values_mut().fill(Listed::No);
        self.altered.clear();
        true
    }

    pub(crate) fn objective(&self) -> objective::Id {
        self.objective
    }

    // The active objective is scaled by 2^-exponent.
    pub(crate) fn exponent(&self) -> i32 {
        self.exponent
    }

    pub(crate) fn activated(&self) -> i32 {
        self.activated
    }

    // The active objective at 2^-exponent instead: every cost, true, perturbed, shifted and
    // working, multiplied by the power of two between the two exponents, which is exact for
    // costs of at most 2^46 at any exponent from 0 to 62, so going back is bit for bit.
    pub(crate) fn rescale(&mut self, exponent: i32) -> counter::Pass {
        let factor = scale::Scaling::power(self.exponent.saturating_sub(exponent));
        for values in [
            &mut self.base,
            &mut self.perturbation,
            &mut self.shift,
            &mut self.working,
        ] {
            for value in values.values_mut() {
                *value *= factor;
            }
        }
        self.exponent = exponent;
        counter::Pass::over(u64::from(self.working.count()))
    }

    pub(crate) fn restore(&mut self) {
        for &var in &self.altered {
            if let (Some(perturbation), Some(shift), Some(working), Some(&base), Some(listed)) = (
                self.perturbation.get_mut(var),
                self.shift.get_mut(var),
                self.working.get_mut(var),
                self.base.get(var),
                self.listed.get_mut(var),
            ) {
                *perturbation = 0.0;
                *shift = 0.0;
                *working = base;
                *listed = Listed::No;
                if base == 0.0 {
                    self.support.remove(var);
                }
            }
        }
        self.altered.clear();
    }

    // Back to the working costs of a hold under the same objective. The true costs are the
    // held ones, so unaltered held costs need only the listed ones restored.
    pub(crate) fn resume(&mut self, held: &Costs) {
        if held.altered.is_empty() {
            self.restore();
            return;
        }

        self.perturbation.clone_from(&held.perturbation);
        self.shift.clone_from(&held.shift);
        self.working.clone_from(&held.working);
        self.altered.clone_from(&held.altered);
        self.listed.clone_from(&held.listed);
        self.support.clone_from(&held.support);
    }

    pub(crate) fn altered(&self) -> bool {
        !self.altered.is_empty()
    }

    pub(crate) fn altered_count(&self) -> usize {
        self.altered.len()
    }

    pub(crate) fn altered_at(&self, slot: usize) -> Option<index::Var> {
        self.altered.get(slot).copied()
    }

    #[cfg(test)]
    pub(crate) fn differs(&self) -> bool {
        self.working.values() != self.base.values()
    }

    pub(crate) fn base(&self, var: index::Var) -> Result<f64, invariant::Error> {
        self.base
            .get(var)
            .copied()
            .ok_or(invariant::Error { at: "cost::base" })
    }

    pub(crate) fn largest(&self) -> f64 {
        self.base
            .values()
            .iter()
            .fold(0.0, |largest: f64, cost| largest.max(cost.abs()))
    }

    pub(crate) fn working_slice(&self) -> &[f64] {
        self.working.values()
    }

    pub(crate) fn working(&self, var: index::Var) -> Result<f64, invariant::Error> {
        self.working.get(var).copied().ok_or(invariant::Error {
            at: "cost::working",
        })
    }

    pub(crate) fn working_values(&self) -> &[f64] {
        self.working.values()
    }

    pub(super) fn support(&self) -> &Support {
        &self.support
    }

    pub(crate) fn shift(&mut self, var: index::Var, delta: f64) -> Result<(), invariant::Error> {
        let missing = invariant::Error { at: "cost::shift" };
        if delta != 0.0 {
            self.alter(var)?;
        }

        *self.shift.get_mut(var).ok_or(missing)? += delta;
        *self.working.get_mut(var).ok_or(missing)? += delta;
        Ok(())
    }

    // Replaces the variable's perturbation and returns how far its working cost moved.
    pub(crate) fn perturb(&mut self, var: index::Var, value: f64) -> Result<f64, invariant::Error> {
        let missing = invariant::Error {
            at: "cost::perturb",
        };
        if value != 0.0 {
            self.alter(var)?;
        }
        let previous = self.perturbation.get_mut(var).ok_or(missing)?;
        let delta = value - *previous;

        *previous = value;
        *self.working.get_mut(var).ok_or(missing)? += delta;
        Ok(delta)
    }

    // Lists the variable the first time its working cost leaves the true one.
    fn alter(&mut self, var: index::Var) -> Result<(), invariant::Error> {
        let missing = invariant::Error { at: "cost::alter" };
        let listed = self.listed.get_mut(var).ok_or(missing)?;

        if *listed == Listed::No {
            *listed = Listed::Yes;
            self.altered.push(var);
        }
        self.support.insert(var)
    }
}

impl Support {
    const BITS: u32 = u64::BITS;

    // Bitmask words of the variables whose working cost may be nonzero.
    pub(super) fn words(&self) -> &[u64] {
        &self.words
    }

    // What a pass over the members reads: the words, and a member each.
    pub(super) fn reads(&self) -> u64 {
        self.words
            .iter()
            .map(|word| u64::from(word.count_ones()))
            .sum::<u64>()
            .saturating_add(self.words.len() as u64)
    }

    fn new(vars: u32) -> Support {
        Support {
            words: vec![0; vars.div_ceil(Support::BITS) as usize],
        }
    }

    // Room for one more variable, outside the support.
    fn append(&mut self, vars: u32) {
        self.words.resize(vars.div_ceil(Support::BITS) as usize, 0);
    }

    // Exactly the variables whose cost here is not zero.
    fn rebuild(&mut self, costs: &[f64]) {
        self.words.clear();
        self.words
            .extend(costs.chunks(Support::BITS as usize).map(|chunk| {
                (0..).zip(chunk).fold(
                    0,
                    |word: u64, (bit, &cost)| {
                        if cost == 0.0 { word } else { word | 1 << bit }
                    },
                )
            }));
    }

    fn insert(&mut self, var: index::Var) -> Result<(), invariant::Error> {
        let word = self
            .words
            .get_mut(var.slot() / Support::BITS as usize)
            .ok_or(invariant::Error {
                at: "support::insert",
            })?;
        *word |= Support::bit(var);
        Ok(())
    }

    // A variable outside the words is no member, so there is nothing to remove.
    fn remove(&mut self, var: index::Var) {
        if let Some(word) = self.words.get_mut(var.slot() / Support::BITS as usize) {
            *word &= !Support::bit(var);
        }
    }

    fn bit(var: index::Var) -> u64 {
        1 << (var.slot() % Support::BITS as usize)
    }
}

// Field by field, so that copying into an existing value reuses its buffers.
impl Clone for Support {
    fn clone(&self) -> Support {
        Support {
            words: self.words.clone(),
        }
    }

    fn clone_from(&mut self, source: &Support) {
        self.words.clone_from(&source.words);
    }
}

// Whether a variable is already on the list of altered working costs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Listed {
    No,
    Yes,
}
