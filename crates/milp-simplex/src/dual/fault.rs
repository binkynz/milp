//! Test fault-injection knobs for the factored basis and recovery ladder.

use crate::dual::recompute;
use crate::engine::tolerance;
use crate::index::Key as _;
use crate::{slot, sparse, state};

// Faults a test injects into the factored basis to drive the recovery ladder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Fault {
    pub(crate) singular: Singular,
    pub(crate) mismatch: Mismatch,
    pub(crate) check: Check,
    pub(crate) corruption: Corruption,
}

impl Fault {
    pub(crate) fn agreement(&self, agreement: tolerance::Agreement) -> tolerance::Agreement {
        match self.mismatch {
            Mismatch::Off => agreement,
            Mismatch::Always => tolerance::Agreement::Reject,
        }
    }

    pub(crate) fn health(&self, honest: recompute::Health) -> recompute::Health {
        self.check.health(honest)
    }

    // The matrix the next refactorisation sees: the first basic structural's column emptied,
    // which makes the basis singular, while the fault lasts.
    pub(crate) fn matrix(
        &mut self,
        state: &state::State,
        matrix: &sparse::Lines<slot::Row, f64>,
    ) -> Option<sparse::Lines<slot::Row, f64>> {
        if !self.singular.strikes() {
            return None;
        }

        let structurals = matrix.count();
        let emptied = state
            .partition()
            .positions()
            .map(|(_, var)| var.slot())
            .find(|&slot| slot < structurals as usize)?;
        Some(sparse::Lines::from_lines((0..structurals).map(|column| {
            matrix
                .line(column)
                .into_iter()
                .flatten()
                .filter(move |_| column as usize != emptied)
        })))
    }
}

// Which refactorisations come out singular: after `after` clean ones, the next `count`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Singular {
    pub(crate) after: u32,
    pub(crate) count: u32,
}

impl Singular {
    // Whether this refactorisation is struck, counting it either way.
    pub(crate) fn strikes(&mut self) -> bool {
        if self.after > 0 {
            self.after -= 1;
            return false;
        }
        if self.count == 0 {
            return false;
        }

        self.count -= 1;
        true
    }
}

// What every rebuild check reports while the fault lasts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Check {
    #[default]
    Honest,
    // The all-ones test solve misses, whatever the threshold.
    SolveError,
    // The residuals fail, whatever the threshold.
    Residual,
}

impl Check {
    pub(crate) fn health(self, honest: recompute::Health) -> recompute::Health {
        match (self, honest) {
            (Check::Honest, _) => honest,
            (Check::SolveError, recompute::Health::Clean) => recompute::Health::SolveError,
            (Check::SolveError, _) => honest,
            (Check::Residual, _) => recompute::Health::Residual,
        }
    }
}

// Whether a test corrupted the factor, which a refactorisation clears. The debug audit holds
// incremental updates to a recomputation on the same factor, so it has nothing to say about one
// broken on purpose; the checks a release build runs are what the corruption is meant to meet.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Corruption {
    #[default]
    Clean,
    Injected,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Mismatch {
    #[default]
    Off,
    // Every pivot's two computations disagree.
    Always,
}
