//! Steepest-edge row scoring, division-free cross-multiplication comparison, and CHUZR tally.

use milp_core::index::Key as _;

use super::shortlist;
use crate::counter::{self, diagnostics as counter_diag};
use crate::dual::{devex_weight as weight, pivot};
use crate::session;
use crate::slot;
use crate::state::{self, domain};

#[derive(Clone, Copy)]
pub(super) struct Rows<'a> {
    basics: &'a [slot::Var],
    primal: &'a [f64],
    scaled: &'a [domain::Scaled],
    strict: &'a [f64],
    weights: &'a [f64],
    allowance: domain::Allowance,
    missing: session::InvariantError,
}

impl<'a> Rows<'a> {
    pub(super) fn new(
        state: &'a state::State,
        weights: &'a weight::Weights,
        allowance: domain::Allowance,
        at: &'static &'static str,
    ) -> Rows<'a> {
        Rows {
            basics: state.partition().basic_slice(),
            primal: state.primal().values(),
            scaled: state.domain().scaled_slice(),
            strict: state.domain().strict_slice(),
            weights: weights.values(),
            allowance,
            missing: session::InvariantError { at },
        }
    }

    #[inline]
    pub(super) fn row_infeasibility_with<const STRICT: bool>(
        &self,
        position: slot::Position,
        tol: f64,
    ) -> Result<(slot::Var, f64), session::InvariantError> {
        let var = *self.basics.get(position.slot()).ok_or(self.missing)?;
        let slot = var.slot();
        let value = *self.primal.get(slot).ok_or(self.missing)?;
        let bounds = *self.scaled.get(slot).ok_or(self.missing)?;
        let tolerance = if STRICT {
            tol * *self.strict.get(slot).ok_or(self.missing)?
        } else {
            tol
        };
        Ok((
            var,
            domain::Domain::violation_with(bounds, value, tolerance),
        ))
    }

    #[inline]
    pub(super) fn allowance_parts(&self) -> (bool, f64) {
        match self.allowance {
            domain::Allowance::Loose(tol) => (false, tol),
            domain::Allowance::Strict(tol) => (true, tol),
        }
    }

    #[inline]
    pub(super) fn row_infeasibility(
        &self,
        position: slot::Position,
    ) -> Result<(slot::Var, f64), session::InvariantError> {
        let var = *self.basics.get(position.slot()).ok_or(self.missing)?;
        let infeasibility = self.var_infeasibility(var)?;
        Ok((var, infeasibility))
    }

    #[inline]
    pub(super) fn var_infeasibility(&self, var: slot::Var) -> Result<f64, session::InvariantError> {
        let slot = var.slot();
        let value = *self.primal.get(slot).ok_or(self.missing)?;
        let bounds = *self.scaled.get(slot).ok_or(self.missing)?;
        let tolerance = match self.allowance {
            domain::Allowance::Loose(tolerance) => tolerance,
            domain::Allowance::Strict(tolerance) => {
                tolerance * *self.strict.get(slot).ok_or(self.missing)?
            }
        };
        Ok(domain::Domain::violation_with(bounds, value, tolerance))
    }

    #[inline]
    pub(super) fn weight(&self, position: slot::Position) -> Result<f64, session::InvariantError> {
        self.weights
            .get(position.slot())
            .copied()
            .ok_or(self.missing)
    }
}

// The best leaving row so far, its steepest-edge score δ²/w, and whether another row met that
// score, so that the second key decided between them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Choice {
    pub(super) score: f64,
    pub(super) leaving: pivot::Leaving,
    tie: pivot::Tie,
}

impl Choice {
    // The larger score, ties to the smaller basic variable.
    #[inline]
    pub(crate) fn better(
        current: Option<Choice>,
        position: slot::Position,
        var: slot::Var,
        (infeasibility, weight): (f64, f64),
    ) -> Option<Choice> {
        let score = Choice::score(infeasibility, weight);
        Choice::better_with_score(current, position, var, infeasibility, score)
    }

    // Same ordering as `better` reusing an already-computed `score = δ²/w`.
    #[inline]
    pub(crate) fn better_with_score(
        current: Option<Choice>,
        position: slot::Position,
        var: slot::Var,
        infeasibility: f64,
        score: f64,
    ) -> Option<Choice> {
        let replaces = match &current {
            None => true,
            Some(top) => score > top.score || (score == top.score && var < top.leaving.var),
        };
        let tie = match &current {
            Some(top) if score == top.score => pivot::Tie::Tied,
            _ => pivot::Tie::Alone,
        };
        if !replaces {
            return current.map(|top| Choice {
                tie: top.tie.or(tie),
                ..top
            });
        }

        Some(Choice {
            score,
            leaving: pivot::Leaving {
                position,
                var,
                infeasibility,
            },
            tie,
        })
    }

    // The steepest-edge score δ²/w a row is chosen by.
    pub(crate) fn score(infeasibility: f64, weight: f64) -> f64 {
        infeasibility * infeasibility / weight
    }

    pub(crate) fn tie(&self) -> pivot::Tie {
        self.tie
    }

    pub(crate) fn leaving(self) -> pivot::Leaving {
        self.leaving
    }
}

// Running best candidate maintained by division-free cross-multiplication within `[1e-75, 1e75]`,
// lazily evaluating exact `sq / weight` division only when magnitudes exit that safe band or a
// challenger lands within `Shortlist::TIE_REL_EPS`.
#[derive(Clone, Copy, Debug)]
pub(super) struct CrossBest {
    sq: f64,
    weight: f64,
    score: Option<f64>,
    leaving: pivot::Leaving,
    tie: pivot::Tie,
    in_band: bool,
}

impl CrossBest {
    const MIN_MAG: f64 = 1.0e-75;
    const MAX_MAG: f64 = 1.0e75;

    #[inline]
    fn in_safe_band(sq: f64, weight: f64) -> bool {
        (Self::MIN_MAG..=Self::MAX_MAG).contains(&sq)
            && (Self::MIN_MAG..=Self::MAX_MAG).contains(&weight)
    }

    #[inline]
    pub(super) fn first(
        position: slot::Position,
        var: slot::Var,
        infeasibility: f64,
        weight: f64,
        sq: f64,
    ) -> CrossBest {
        CrossBest {
            sq,
            weight,
            score: None,
            leaving: pivot::Leaving {
                position,
                var,
                infeasibility,
            },
            tie: pivot::Tie::Alone,
            in_band: Self::in_safe_band(sq, weight),
        }
    }

    #[inline]
    pub(super) fn consider(
        mut self,
        position: slot::Position,
        var: slot::Var,
        infeasibility: f64,
        weight: f64,
        sq: f64,
    ) -> CrossBest {
        let cand_in_band = Self::in_safe_band(sq, weight);
        if self.in_band && cand_in_band {
            let lhs = sq * self.weight;
            let rhs = self.sq * weight;
            if lhs < rhs * (1.0 - shortlist::Shortlist::TIE_REL_EPS) {
                return self;
            }
            if lhs > rhs * (1.0 + shortlist::Shortlist::TIE_REL_EPS) {
                return CrossBest::first(position, var, infeasibility, weight, sq);
            }
        }

        let top_score = *self
            .score
            .get_or_insert_with(|| Choice::score(self.leaving.infeasibility, self.weight));
        let score = Choice::score(infeasibility, weight);
        let tie = if score == top_score {
            pivot::Tie::Tied
        } else {
            pivot::Tie::Alone
        };
        let replaces = score > top_score || (score == top_score && var < self.leaving.var);
        if !replaces {
            self.tie = self.tie.or(tie);
            return self;
        }

        CrossBest {
            sq,
            weight,
            score: Some(score),
            leaving: pivot::Leaving {
                position,
                var,
                infeasibility,
            },
            tie,
            in_band: cand_in_band,
        }
    }

    pub(super) fn into_choice(self) -> Choice {
        Choice {
            score: self
                .score
                .unwrap_or_else(|| Choice::score(self.leaving.infeasibility, self.weight)),
            leaving: self.leaving,
            tie: self.tie,
        }
    }
}

// How CHUZR's choice was ordered: whatever order rows are looked at in, or only a scan in
// position order gives it, as when a violation is not a number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Order {
    Free,
    Positions,
}

// What CHUZR measured about itself since it was last taken: the ties it broke and the list
// lengths it scanned. Only the counted scans add to it, never a debug check's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Tally {
    ties: u64,
    // The lengths `listed` holds.
    scans: u64,
    listed: counter::Histogram,
}

impl Tally {
    // The infeasibility list's length at one CHUZR.
    pub(super) fn listed(&mut self, listed: u64) {
        self.listed.record(listed as f64);
        self.scans = self.scans.saturating_add(1);
    }

    #[cfg(debug_assertions)]
    pub(super) const fn scans(&self) -> u64 {
        self.scans
    }

    // How one CHUZR decision was made: counted once per decision, by whichever scan made it.
    pub(super) fn chose(&mut self, tie: pivot::Tie) {
        self.ties = self.ties.saturating_add(tie.count());
    }

    pub(super) fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
        if self.scans == 0 && self.ties == 0 {
            return;
        }
        let tally = std::mem::take(self);
        diagnostics.search.chuzr_ties = diagnostics.search.chuzr_ties.saturating_add(tally.ties);
        diagnostics.trace.infeasible.absorb(&tally.listed);
    }
}
