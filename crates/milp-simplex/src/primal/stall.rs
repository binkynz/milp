//! Guards that end a primal solve which has stopped getting anywhere.
//!
//! Within one phase, [`Progress`] compares the phase's own measure (the objective, or the sum of
//! infeasibilities) every [`WINDOW`] pivots: after a window without a new best, Bland's rule and
//! the usual one take turns, and a long run of them ends the solve. Between phases, rounding can
//! make every phase-two optimum infeasible again, so the handoffs to phase two are counted over the
//! whole solve.
//!
//! # References
//!
//! - Robert G. Bland (1977). New finite pivoting rules for the simplex method. Mathematics of Operations Research 2(2):103-107.

use milp_core::clock;

use crate::primal::{self, engine_state, phase};
use crate::state;
use crate::{session, solve};

/// Pivots in one phase between two looks at its measure.
const WINDOW: u32 = 2_048;

/// Windows in a row without a new best that end the solve, on top of as many again for every
/// [`IDLE_VARS`] variables: a large degenerate model can escape after tens of them.
const IDLE_WINDOWS: u32 = 64;
const IDLE_VARS: u32 = 16_384;

/// Handoffs to phase two that end the solve, well above what a solve that gets anywhere makes.
const HANDOFFS: u32 = 512;

/// Handoffs left to a solve that had to step past entries too small to pivot on. A basis that needs
/// it may lose feasibility at every refactorisation from there on.
const LAST_RESORT_HANDOFFS: u32 = 32;

/// Relative improvement that counts as a new best.
const IMPROVEMENT: f64 = 1e-11;

/// The best measure the current phase has reached, and how long ago.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Progress {
    phase: phase::PhaseMode,
    pivots: u32,
    best: f64,
    idle: u32,
}

impl Progress {
    pub(super) fn new(phase: phase::PhaseMode) -> Progress {
        Progress {
            phase,
            pivots: 0,
            best: f64::INFINITY,
            idle: 0,
        }
    }

    /// Counts a pivot made in `phase`; true when it closes a window. A new phase starts afresh, and
    /// nothing measured in another says anything of it before its first pivot.
    fn pivoted(&mut self, phase: phase::PhaseMode) -> bool {
        if self.phase != phase {
            *self = Progress::new(phase);
        }
        self.pivots = self.pivots.saturating_add(1);
        let closes = self.pivots >= WINDOW;
        if closes {
            self.pivots = 0;
        }
        closes
    }

    fn close(&mut self, measure: f64) {
        let target = if self.best == f64::INFINITY {
            f64::INFINITY
        } else {
            self.best - IMPROVEMENT * (1.0 + self.best.abs())
        };
        if measure < target {
            self.best = measure;
            self.idle = 0;
        } else {
            self.idle = self.idle.saturating_add(1);
        }
    }

    /// Whether this window prices by Bland's rule: the first after an idle one does, and every
    /// other one until a new best. Bland's rule leaves a cycle, and the usual one is the faster way
    /// out of a merely degenerate vertex.
    pub(super) fn bland(&self, phase: phase::PhaseMode) -> bool {
        self.phase == phase && self.idle % 2 == 1
    }

    fn exhausted(&self, phase: phase::PhaseMode, vars: u32) -> bool {
        self.phase == phase
            && self.idle >= IDLE_WINDOWS.saturating_mul((vars / IDLE_VARS).saturating_add(1))
    }
}

impl engine_state::StallState {
    /// Leaves the solve [`LAST_RESORT_HANDOFFS`] more handoffs at most, however often it is called.
    pub(super) fn enter_last_resort(&mut self) {
        self.handoffs = self.handoffs.max(HANDOFFS - LAST_RESORT_HANDOFFS);
    }
}

impl primal::Primal {
    /// Records a pivot, and looks at the measure of the phase when it closes a window.
    pub(super) fn watch_progress(
        &mut self,
        state: &state::State,
        clock: &mut clock::DetClock,
    ) -> Result<(), session::InvariantError> {
        let phase = self.core.phase.mode();
        if !self.stall.progress.pivoted(phase) {
            return Ok(());
        }
        let (measure, scanned) = match phase {
            phase::PhaseMode::PhaseI => self.core.phase.total_infeasibility(state)?,
            phase::PhaseMode::PhaseII => {
                let (objective, pass) = state.working_objective()?;
                (objective, pass.count())
            }
        };
        self.core.pricing.record_external_scans(scanned, clock);
        self.stall.progress.close(measure);
        Ok(())
    }

    /// The trouble that ends a solve going round in circles, if it is.
    pub(super) fn stuck(&self, vars: u32, primal_tol: f64) -> Option<solve::Trouble> {
        if self.stall.handoffs >= HANDOFFS {
            return Some(solve::Trouble::Residual);
        }
        let unshifted = !self.core.perturbation.allows_primal_shift(primal_tol)
            && self.stall.unperturbed_stall_pivots >= primal::UNPERTURBED_STALL_LIMIT;
        (unshifted || self.stall.progress.exhausted(self.core.phase.mode(), vars))
            .then_some(solve::Trouble::Dual)
    }
}

#[cfg(test)]
mod tests {
    use crate::primal::{engine_state, phase, stall};

    fn window(progress: &mut stall::Progress, phase: phase::PhaseMode, measure: f64) {
        for _ in 1..stall::WINDOW {
            assert!(!progress.pivoted(phase));
        }
        assert!(progress.pivoted(phase));
        progress.close(measure);
    }

    #[test]
    fn idle_windows_alternate_bland_then_exhaust_and_a_new_best_clears_them() {
        let two = phase::PhaseMode::PhaseII;
        let mut progress = stall::Progress::new(two);
        window(&mut progress, two, 5.0);
        assert!(!progress.bland(two));
        window(&mut progress, two, 5.0);
        assert!(progress.bland(two));
        window(&mut progress, two, 5.0);
        assert!(!progress.bland(two));
        window(&mut progress, two, 5.0);
        assert!(progress.bland(two));
        window(&mut progress, two, -5.0);
        assert!(!progress.bland(two));

        for _ in 0..stall::IDLE_WINDOWS / 2 {
            assert!(!progress.exhausted(two, 0));
            // Neither rounding nor a measure that is not a number is progress.
            window(&mut progress, two, -5.0 - 1e-12);
            window(&mut progress, two, f64::NAN);
        }
        assert!(progress.exhausted(two, 0));
        assert!(!progress.exhausted(two, stall::IDLE_VARS));
    }

    #[test]
    fn a_last_resort_leaves_a_few_handoffs_and_never_grants_more() {
        let mut state = engine_state::StallState::new();
        state.enter_last_resort();
        assert_eq!(
            stall::HANDOFFS - state.handoffs,
            stall::LAST_RESORT_HANDOFFS
        );
        state.handoffs += 3;
        state.enter_last_resort();
        assert_eq!(
            stall::HANDOFFS - state.handoffs,
            stall::LAST_RESORT_HANDOFFS - 3
        );
    }

    #[test]
    fn a_phase_change_starts_a_fresh_measure() {
        let (one, two) = (phase::PhaseMode::PhaseI, phase::PhaseMode::PhaseII);
        let mut progress = stall::Progress::new(two);
        window(&mut progress, two, -1e9);
        window(&mut progress, two, -1e9);
        assert!(progress.bland(two));
        window(&mut progress, one, 3.0);
        assert!(!progress.bland(one));
    }

    #[test]
    fn an_exhausted_phase_says_nothing_of_the_next_before_its_first_pivot() {
        let (one, two) = (phase::PhaseMode::PhaseI, phase::PhaseMode::PhaseII);
        for (left, entered) in [(one, two), (two, one)] {
            let mut progress = stall::Progress::new(left);
            for _ in 0..=stall::IDLE_WINDOWS + 1 {
                window(&mut progress, left, 1.0);
            }
            assert!(progress.exhausted(left, 0) && progress.bland(left));
            assert!(!progress.exhausted(entered, 0) && !progress.bland(entered));
        }
    }
}
