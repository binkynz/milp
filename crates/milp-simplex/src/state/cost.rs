//! True, perturbed and shifted working costs (cost shifting).
//!
//! Restore touches only altered variables; `Support` sums the working objective only over variables whose working cost may be nonzero (path-identical).
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
//! - Philip E. Gill, Walter Murray, Michael A. Saunders, Margaret H. Wright (1989). A practical anti-cycling procedure for linearly constrained optimization. Mathematical Programming 45(1-3):437-474.

use milp_core::index::{self, Key as _};

use crate::model::{self, objective};
use crate::{counter, scale, session, slot};

// The active objective's true costs in its scaled units, and the working costs the iterations
// price with: true costs plus the perturbation plus the shifts, kept equal to their sum. The
// variables whose working cost moved off the true one are listed, so restoring touches only them,
// and the support holds every variable whose working cost may be nonzero.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Costs {
    vectors: CostVectors,
    tracking: CostTracking,
    active: ActiveObjective,
}

#[derive(Clone, Debug, PartialEq)]
struct CostVectors {
    base: index::Vec<slot::Var, f64>,
    perturbation: index::Vec<slot::Var, f64>,
    shift: index::Vec<slot::Var, f64>,
    working: index::Vec<slot::Var, f64>,
}

#[derive(Clone, Debug, PartialEq)]
struct CostTracking {
    altered: Vec<slot::Var>,
    listed: index::Vec<slot::Var, Listed>,
    support: Support,
}

#[derive(Clone, Debug, PartialEq)]
struct HeldCostVectors {
    perturbation: index::Vec<slot::Var, f64>,
    shift: index::Vec<slot::Var, f64>,
    working: index::Vec<slot::Var, f64>,
}

/// Minimal held working-cost delta, reusing buffers in place across repeated holds.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HeldCosts {
    altered: Option<(HeldCostVectors, CostTracking)>,
    #[cfg(debug_assertions)]
    objective: objective::Id,
}

impl HeldCosts {
    #[cfg(debug_assertions)]
    pub(crate) fn objective(&self) -> objective::Id {
        self.objective
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ActiveObjective {
    id: objective::Id,
    // The exponent the active objective is scaled by now, and the one its activation chose.
    exponent: i32,
    activated: i32,
}

// The variables whose working cost may be nonzero, one bit each in variable order: every one
// with a true cost, and every one the perturbation or a shift has moved since. Every other
// working cost is zero, so a sum over the working costs that visits only these, in order, leaves
// out zero terms alone.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Support {
    words: Vec<u64>,
}

impl Costs {
    pub(crate) fn new(vars: u32) -> Costs {
        let mut zeros = index::Vec::new();
        zeros.fill(vars, 0.0);
        let mut listed = index::Vec::new();
        listed.fill(vars, Listed::No);

        Costs {
            vectors: CostVectors {
                base: zeros.clone(),
                perturbation: zeros.clone(),
                shift: zeros.clone(),
                working: zeros,
            },
            tracking: CostTracking {
                altered: Vec::new(),
                listed,
                support: Support::new(vars),
            },
            active: ActiveObjective {
                id: objective::Id::new(0),
                exponent: 0,
                activated: 0,
            },
        }
    }

    // A new row's logical, which costs nothing in every objective.
    pub(crate) fn append(&mut self) {
        self.vectors.base.push(0.0);
        self.vectors.perturbation.push(0.0);
        self.vectors.shift.push(0.0);
        self.vectors.working.push(0.0);
        self.tracking.listed.push(Listed::No);
        self.tracking.support.append(self.vectors.working.count());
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

        self.vectors.base.values_mut().fill(0.0);
        for &(var, cost) in costs {
            if let Some(slot) = self.vectors.base.get_mut(var) {
                *slot = cost as f64 * factor * scaling.column_factor(var);
            }
        }
        self.tracking.support.rebuild(self.vectors.base.values());
        self.active = ActiveObjective {
            id: objective,
            exponent,
            activated: exponent,
        };
        self.vectors.perturbation.values_mut().fill(0.0);
        self.vectors.shift.values_mut().fill(0.0);
        self.vectors
            .working
            .values_mut()
            .copy_from_slice(self.vectors.base.values());
        self.tracking.listed.values_mut().fill(Listed::No);
        self.tracking.altered.clear();
        true
    }

    pub(crate) fn objective(&self) -> objective::Id {
        self.active.id
    }

    // The active objective is scaled by 2^-exponent.
    pub(crate) fn exponent(&self) -> i32 {
        self.active.exponent
    }

    pub(crate) fn activated(&self) -> i32 {
        self.active.activated
    }

    // The active objective at 2^-exponent instead: every cost, true, perturbed, shifted and
    // working, multiplied by the power of two between the two exponents, which is exact for
    // costs of at most 2^46 at any exponent from 0 to 62, so going back is bit for bit.
    pub(crate) fn rescale(&mut self, exponent: i32) -> counter::Pass {
        let factor = scale::Scaling::power(self.active.exponent.saturating_sub(exponent));
        for values in [
            &mut self.vectors.base,
            &mut self.vectors.perturbation,
            &mut self.vectors.shift,
            &mut self.vectors.working,
        ] {
            for value in values.values_mut() {
                *value *= factor;
            }
        }
        self.active.exponent = exponent;
        counter::Pass::over(u64::from(self.vectors.working.count()))
    }

    pub(crate) fn restore(&mut self) {
        for &var in &self.tracking.altered {
            if let (Some(perturbation), Some(shift), Some(working), Some(&base), Some(listed)) = (
                self.vectors.perturbation.get_mut(var),
                self.vectors.shift.get_mut(var),
                self.vectors.working.get_mut(var),
                self.vectors.base.get(var),
                self.tracking.listed.get_mut(var),
            ) {
                *perturbation = 0.0;
                *shift = 0.0;
                *working = base;
                *listed = Listed::No;
                if base == 0.0 {
                    self.tracking.support.remove(var);
                }
            }
        }
        self.tracking.altered.clear();
    }

    // Back to the working costs of a hold under the same objective. The true costs are the
    // held ones, so unaltered held costs need only the listed ones restored.
    // The entries a full copy of the costs writes: its four cost vectors, the altered list,
    // the listed flags and the support's words.
    pub(crate) fn footprint(&self) -> u64 {
        let vectors = &self.vectors;
        let tracking = &self.tracking;
        counter::copied([
            vectors.base.len(),
            vectors.perturbation.len(),
            vectors.shift.len(),
            vectors.working.len(),
            tracking.altered.len(),
            tracking.listed.len(),
            tracking.support.words.len(),
        ])
    }

    // The entries `resume` from `held` writes: the altered variables alone when the hold had
    // none, otherwise every vector it copies but the true costs.
    pub(crate) fn resumed_footprint(&self, held: &Costs) -> u64 {
        if held.tracking.altered.is_empty() {
            return counter::copied([self.tracking.altered.len()]);
        }
        let tracking = &held.tracking;
        counter::copied([
            held.vectors.perturbation.len(),
            held.vectors.shift.len(),
            held.vectors.working.len(),
            tracking.altered.len(),
            tracking.listed.len(),
            tracking.support.words.len(),
        ])
    }

    // The entries `capture_hold` / `overwrite_hold` writes: none when unaltered, otherwise every
    // vector it copies but the true costs.
    pub(crate) fn hold_footprint(&self) -> u64 {
        if self.tracking.altered.is_empty() {
            return 0;
        }
        let vectors = &self.vectors;
        let tracking = &self.tracking;
        counter::copied([
            vectors.perturbation.len(),
            vectors.shift.len(),
            vectors.working.len(),
            tracking.altered.len(),
            tracking.listed.len(),
            tracking.support.words.len(),
        ])
    }

    pub(crate) fn capture_hold(&self) -> HeldCosts {
        let mut held = HeldCosts {
            altered: None,
            #[cfg(debug_assertions)]
            objective: self.active.id,
        };
        self.overwrite_hold(&mut held);
        held
    }

    pub(crate) fn overwrite_hold(&self, held: &mut HeldCosts) {
        #[cfg(debug_assertions)]
        {
            held.objective = self.active.id;
        }
        if self.tracking.altered.is_empty() {
            held.altered = None;
            return;
        }
        match &mut held.altered {
            Some((vectors, tracking)) => {
                vectors.perturbation.clone_from(&self.vectors.perturbation);
                vectors.shift.clone_from(&self.vectors.shift);
                vectors.working.clone_from(&self.vectors.working);
                tracking.altered.clone_from(&self.tracking.altered);
                tracking.listed.clone_from(&self.tracking.listed);
                tracking.support.clone_from(&self.tracking.support);
            }
            None => {
                held.altered = Some((
                    HeldCostVectors {
                        perturbation: self.vectors.perturbation.clone(),
                        shift: self.vectors.shift.clone(),
                        working: self.vectors.working.clone(),
                    },
                    self.tracking.clone(),
                ));
            }
        }
    }

    pub(crate) fn resumed_hold_footprint(&self, held: &HeldCosts) -> u64 {
        match &held.altered {
            None => counter::copied([self.tracking.altered.len()]),
            Some((vectors, tracking)) => counter::copied([
                vectors.perturbation.len(),
                vectors.shift.len(),
                vectors.working.len(),
                tracking.altered.len(),
                tracking.listed.len(),
                tracking.support.words.len(),
            ]),
        }
    }

    pub(crate) fn resume_hold(&mut self, held: &HeldCosts) {
        let Some((vectors, tracking)) = &held.altered else {
            self.restore();
            return;
        };
        self.vectors.perturbation.clone_from(&vectors.perturbation);
        self.vectors.shift.clone_from(&vectors.shift);
        self.vectors.working.clone_from(&vectors.working);
        self.tracking.altered.clone_from(&tracking.altered);
        self.tracking.listed.clone_from(&tracking.listed);
        self.tracking.support.clone_from(&tracking.support);
    }

    pub(crate) fn altered(&self) -> bool {
        !self.tracking.altered.is_empty()
    }

    pub(crate) fn altered_count(&self) -> usize {
        self.tracking.altered.len()
    }

    pub(crate) fn altered_at(&self, slot: usize) -> Option<slot::Var> {
        self.tracking.altered.get(slot).copied()
    }

    pub(crate) fn base(&self, var: slot::Var) -> Result<f64, session::InvariantError> {
        self.vectors
            .base
            .get(var)
            .copied()
            .ok_or(session::InvariantError { at: &"cost::base" })
    }

    pub(crate) fn largest(&self) -> f64 {
        // A maximum passes over NaN and is the same in any order, so lanes give the same bits.
        let (chunks, rest) = self.vectors.base.values().as_chunks::<8>();
        let mut lanes = [0.0_f64; 8];
        for chunk in chunks {
            for (lane, cost) in lanes.iter_mut().zip(chunk) {
                let size = cost.abs();
                *lane = if size > *lane { size } else { *lane };
            }
        }
        lanes
            .iter()
            .chain(rest)
            .fold(0.0, |largest: f64, cost| largest.max(cost.abs()))
    }

    pub(crate) fn working_slice(&self) -> &[f64] {
        self.vectors.working.values()
    }

    pub(crate) fn working(&self, var: slot::Var) -> Result<f64, session::InvariantError> {
        self.vectors
            .working
            .get(var)
            .copied()
            .ok_or(session::InvariantError {
                at: &"cost::working",
            })
    }

    pub(crate) fn working_values(&self) -> &[f64] {
        self.vectors.working.values()
    }

    pub(crate) fn support(&self) -> &Support {
        &self.tracking.support
    }

    pub(crate) fn shift(
        &mut self,
        var: slot::Var,
        delta: f64,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError { at: &"cost::shift" };
        if delta != 0.0 {
            self.alter(var)?;
        }

        *self.vectors.shift.get_mut(var).ok_or(missing)? += delta;
        *self.vectors.working.get_mut(var).ok_or(missing)? += delta;
        Ok(())
    }

    // Replaces the variable's perturbation and returns how far its working cost moved.
    pub(crate) fn perturb(
        &mut self,
        var: slot::Var,
        value: f64,
    ) -> Result<f64, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"cost::perturb",
        };
        if value != 0.0 {
            self.alter(var)?;
        }
        let previous = self.vectors.perturbation.get_mut(var).ok_or(missing)?;
        let delta = value - *previous;

        *previous = value;
        *self.vectors.working.get_mut(var).ok_or(missing)? += delta;
        Ok(delta)
    }

    // Lists the variable the first time its working cost leaves the true one.
    fn alter(&mut self, var: slot::Var) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError { at: &"cost::alter" };
        let listed = self.tracking.listed.get_mut(var).ok_or(missing)?;

        if *listed == Listed::No {
            *listed = Listed::Yes;
            self.tracking.altered.push(var);
        }
        self.tracking.support.insert(var)
    }
}

impl Support {
    const BITS: u32 = u64::BITS;

    // Bitmask words of the variables whose working cost may be nonzero.
    pub(crate) fn words(&self) -> &[u64] {
        &self.words
    }

    // What a pass over the members reads: the words, and a member each.
    pub(crate) fn reads(&self) -> u64 {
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

    fn insert(&mut self, var: slot::Var) -> Result<(), session::InvariantError> {
        let word = self
            .words
            .get_mut(var.slot() / Support::BITS as usize)
            .ok_or(session::InvariantError {
                at: &"support::insert",
            })?;
        *word |= Support::bit(var);
        Ok(())
    }

    // A variable outside the words is no member, so there is nothing to remove.
    fn remove(&mut self, var: slot::Var) {
        if let Some(word) = self.words.get_mut(var.slot() / Support::BITS as usize) {
            *word &= !Support::bit(var);
        }
    }

    fn bit(var: slot::Var) -> u64 {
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

#[cfg(test)]
mod tests {

    impl super::Costs {
        pub(crate) fn resume(&mut self, held: &super::Costs) {
            if held.tracking.altered.is_empty() {
                self.restore();
                return;
            }

            self.vectors
                .perturbation
                .clone_from(&held.vectors.perturbation);
            self.vectors.shift.clone_from(&held.vectors.shift);
            self.vectors.working.clone_from(&held.vectors.working);
            self.tracking.altered.clone_from(&held.tracking.altered);
            self.tracking.listed.clone_from(&held.tracking.listed);
            self.tracking.support.clone_from(&held.tracking.support);
        }

        pub(crate) fn differs(&self) -> bool {
            self.vectors.working.values() != self.vectors.base.values()
        }
    }
}
