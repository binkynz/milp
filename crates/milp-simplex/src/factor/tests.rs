//! Unit tests for LU factorization, updates, and numerical stability paths.

mod amortised;
mod dense_cancel;
mod harness;
mod hot_start;
mod repair;
mod routes_residuals;
mod updates;

use std::collections::BTreeSet;

use milp_core::index;

use crate::factor;
use crate::session;
use crate::slot;
use crate::sparse;

// Every node a plain search from `seeds` meets, `leads` listing what each one leads to.
pub(super) fn reached<'a>(
    seeds: impl IntoIterator<Item = u32>,
    leads: impl Fn(u32) -> &'a [u32],
) -> BTreeSet<u32> {
    let mut met = BTreeSet::new();
    let mut waiting: Vec<u32> = seeds.into_iter().collect();
    while let Some(node) = waiting.pop() {
        if met.insert(node) {
            waiting.extend(leads(node));
        }
    }
    met
}

impl factor::Factor {
    pub(crate) fn factorise(
        &mut self,
        basic: &mut index::Vec<slot::Position, slot::Var>,
        matrix: &sparse::Lines<slot::Row, f64>,
    ) -> Result<factor::Factorised, session::InvariantError> {
        self.factorise_with_cancel(basic, matrix, None)
    }

    pub(crate) fn resumes_as(&self, other: &factor::Factor) -> bool {
        (
            &self.factors,
            self.schedule.policy,
            self.schedule.density,
            self.stats,
        ) == (
            &other.factors,
            other.schedule.policy,
            other.schedule.density,
            other.stats,
        )
    }

    pub(crate) fn threshold(&self) -> f64 {
        self.schedule.policy.threshold()
    }

    pub(crate) fn update_limit(&self) -> u32 {
        self.schedule.policy.limit()
    }

    pub(crate) fn clean_streak(&self) -> u32 {
        self.schedule.policy.clean_streak()
    }

    pub(crate) fn base_threshold(&self) -> f64 {
        self.schedule.policy.base_threshold()
    }

    pub(crate) fn set_update_limit(&mut self, limit: u32) {
        self.schedule.policy.set_limit(limit);
    }

    pub(crate) fn clear_amortised_cost(&mut self) {
        self.schedule.policy.clear_amortised_cost();
    }

    // Scales one pivot of U, so solves with the factor go wrong until the next refactorisation.
    pub(crate) fn corrupt(&mut self, times: f64) -> Result<(), session::InvariantError> {
        self.factors.updating();
        self.factors.upper.corrupt(times)
    }
}
