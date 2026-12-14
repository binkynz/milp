//! Deterministic primal anti-degeneracy cost and interior RHS perturbation.
//!
//! Tracks sustained zero-step degeneracy via a continuous exponential moving average and applies
//! deterministic `SplitMix64` perturbations to non-fixed nonbasic working costs (maintaining current
//! reduced-cost signs without extra BTRANs) paired with small interior displacements on tight owned
//! basic variables (kept strictly separate from exact `domain::Domain` boxes and restored by one exact
//! recomputation at polish).
//!
//! # References
//!
//! - Philip Wolfe (1963). A technique for resolving degeneracy in linear programming. Journal of the Society for Industrial and Applied Mathematics 11(2):205-211.
//! - Philip E. Gill, Walter Murray, Michael A. Saunders, Margaret H. Wright (1989). A practical anti-cycling procedure for linearly constrained optimization. Mathematical Programming 45(1-3):437-474.
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.

use milp_core::clock;

use crate::basis;
use crate::index::Key as _;
use crate::model;
use crate::primal::{phase, ratio};
use crate::state::{self, partition};
use crate::{policy, scale, session, slot};

/// Continuous EWMA degeneracy threshold activating adaptive perturbation.
const DEGENERATE_EWMA_TRIGGER: f64 = 0.65;

/// Minimum consecutive degenerate pivots required alongside EWMA before activating.
const MIN_DEGEN_STREAK: u32 = 16;

/// Smoothing weight `1 / 8` for degeneracy step classification updates.
const EWMA_ALPHA: f64 = 0.125;

/// Upper cap factor on scaled interior RHS shift relative to slack span.
const MAX_SPAN_SHIFT_FRAC: f64 = 0.125;

/// Upper multiplier cap on repeated perturbation scale escalations.
const MAX_SCALE_FACTOR: f64 = 16.0;

/// Minimum span multiple of feasibility tolerance before a basic bound accepts interior shift.
const MIN_ROOM_MULTIPLIER: f64 = 16.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PerturbPhase {
    Off,
    Active,
    PolishDisabled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CostShift {
    None,
    Applied,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RhsShift {
    None,
    Applied,
}

/// Manages Phase II cost and interior RHS perturbation state across chunk resumes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Perturbation {
    rule: policy::Perturbation,
    seed: u64,
    base: f64,
    phase: PerturbPhase,
    cost_shift: CostShift,
    rhs_shift: RhsShift,
    epoch: u64,
    scale_factor: f64,
    degen_ewma: f64,
    degen_streak: u32,
}

impl Perturbation {
    pub(crate) fn new(policy: policy::PerturbationPolicy) -> Perturbation {
        Perturbation {
            rule: policy.mode,
            seed: policy.seed,
            base: policy.base,
            phase: PerturbPhase::Off,
            cost_shift: CostShift::None,
            rhs_shift: RhsShift::None,
            epoch: 0,
            scale_factor: 1.0,
            degen_ewma: 0.0,
            degen_streak: 0,
        }
    }

    pub(crate) fn begin(&mut self) {
        self.phase = PerturbPhase::Off;
        self.cost_shift = CostShift::None;
        self.rhs_shift = RhsShift::None;
        self.scale_factor = 1.0;
        self.degen_ewma = 0.0;
        self.degen_streak = 0;
    }

    pub(crate) fn is_active(&self) -> bool {
        self.cost_shift == CostShift::Applied || self.rhs_shift == RhsShift::Applied
    }

    pub(crate) fn disable_for_polish(&mut self) {
        self.phase = PerturbPhase::PolishDisabled;
    }

    pub(crate) fn re_enable(&mut self) {
        if self.phase == PerturbPhase::PolishDisabled {
            self.phase = PerturbPhase::Off;
        }
    }

    pub(crate) fn record_step(&mut self, class: ratio::StepClass) {
        match class {
            ratio::StepClass::Degenerate => {
                self.degen_streak = self.degen_streak.saturating_add(1);
                self.degen_ewma = (1.0 - EWMA_ALPHA) * self.degen_ewma + EWMA_ALPHA;
            }
            ratio::StepClass::Positive => {
                self.degen_streak = 0;
                self.degen_ewma *= 1.0 - EWMA_ALPHA;
            }
        }
    }

    pub(crate) fn should_activate(&self, mode: phase::PhaseMode) -> bool {
        if mode != phase::PhaseMode::PhaseII || self.phase == PerturbPhase::PolishDisabled {
            return false;
        }
        match self.rule {
            policy::Perturbation::Off => false,
            policy::Perturbation::On => self.phase == PerturbPhase::Off,
            policy::Perturbation::Auto => {
                if self.phase == PerturbPhase::Off {
                    self.degen_streak >= MIN_DEGEN_STREAK
                        && self.degen_ewma >= DEGENERATE_EWMA_TRIGGER
                } else {
                    self.degen_streak >= MIN_DEGEN_STREAK.saturating_mul(2)
                        && self.scale_factor < MAX_SCALE_FACTOR
                }
            }
        }
    }

    /// Applies deterministic nonbasic working-cost shifts (`d_N` updated in place) and tight
    /// basic interior shifts (`domain::Domain` unmodified).
    pub(crate) fn apply_phase2(
        &mut self,
        model: &model::Model,
        state: &mut state::State,
        basis: &basis::Basis,
        clock: &mut clock::DetClock,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "primal_perturbation::apply_phase2",
        };
        if self.phase == PerturbPhase::Active {
            self.scale_factor = (self.scale_factor * 2.0).min(MAX_SCALE_FACTOR);
        }
        self.epoch = self.epoch.saturating_add(1);
        self.phase = PerturbPhase::Active;
        self.degen_streak = 0;

        let tolerances = basis.tolerances();
        let primal_tol = tolerances.numerical.feasibility.primal;
        let vars = state.partition().vars();
        let cost_scale = state.costs().largest().max(1.0);
        let cost_mag = (self.base.max(1e-7 * cost_scale)) * self.scale_factor;

        let mut scan_ops = 0_u64;
        for slot in 0..vars {
            scan_ops = scan_ops.saturating_add(1);
            let var = slot::Var::from_slot(slot);
            if state.domain().fixed(var)? || state.rows().saved(var).is_some() {
                continue;
            }
            let status = state.partition().status(var)?;
            let steering = phase::effective_steering(model, state.domain(), var);
            let u = unit_interval(self.seed, self.epoch, slot);
            match status {
                partition::Status::Lower => {
                    if !steering.lower.is_steering() {
                        let delta_c = cost_mag * u;
                        state.perturb(var, delta_c)?;
                        self.cost_shift = CostShift::Applied;
                    }
                }
                partition::Status::Upper => {
                    if !steering.upper.is_steering() {
                        let delta_c = -cost_mag * u;
                        state.perturb(var, delta_c)?;
                        self.cost_shift = CostShift::Applied;
                    }
                }
                partition::Status::Basic(_) => {
                    let (low, up) = state.domain().get(var)?;
                    let span = up - low;
                    if !span.is_finite() || span <= MIN_ROOM_MULTIPLIER * primal_tol {
                        continue;
                    }
                    let x = state.primal().value(var)?;
                    let max_shift = span * MAX_SPAN_SHIFT_FRAC;
                    let shift = (primal_tol * (10.0 + 10.0 * u) * self.scale_factor).min(max_shift);
                    if !steering.lower.is_steering() && x - low <= primal_tol {
                        state.primal_mut().add(var, shift)?;
                        self.rhs_shift = RhsShift::Applied;
                    } else if !steering.upper.is_steering() && up - x <= primal_tol {
                        state.primal_mut().add(var, -shift)?;
                        self.rhs_shift = RhsShift::Applied;
                    }
                }
            }
        }
        clock.record(clock::CounterFamily::Scan, scan_ops);
        clock.record(clock::CounterFamily::Update, scan_ops);
        if self.phase != PerturbPhase::Active {
            return Err(missing);
        }
        Ok(())
    }

    /// Removes active cost and RHS perturbations and restores exact `(x_B, y, d_N)` when factored.
    pub(crate) fn restore(
        &mut self,
        basis: &mut basis::Basis,
        scaling: &scale::Scaling,
        state: &mut state::State,
        clock: &mut clock::DetClock,
    ) -> Result<bool, session::InvariantError> {
        let was_cost = self.cost_shift == CostShift::Applied;
        let was_rhs = self.rhs_shift == RhsShift::Applied;
        if !was_cost && !was_rhs {
            return Ok(false);
        }

        let factored = basis.inverse().status() == basis::inverse::Status::Factored;
        if was_cost {
            state.restore_costs();
            if factored {
                basis.recompute_duals(state, scaling)?;
            }
            self.cost_shift = CostShift::None;
        }
        if was_rhs {
            if factored {
                basis.recompute_primals(scaling, state)?;
            }
            self.rhs_shift = RhsShift::None;
        }
        clock.record(
            clock::CounterFamily::Scan,
            u64::from(state.partition().vars()),
        );
        self.phase = PerturbPhase::PolishDisabled;
        self.degen_streak = 0;
        self.degen_ewma = 0.0;
        Ok(true)
    }
}

fn unit_interval(seed: u64, epoch: u64, slot: u32) -> f64 {
    let mut z = seed
        ^ epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ u64::from(slot).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    // Map upper 53 bits cleanly onto [0.5, 1.0).
    let frac = ((z >> 11) as f64) / ((1_u64 << 53) as f64);
    0.5 + 0.5 * frac
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::clock;

    use crate::index::Key as _;
    use crate::model::{builder, fixture, row};
    use crate::primal::{acceptance, perturbation, phase, pricing, ratio};
    use crate::{basis, counter, policy, scale, slot, state};

    #[test]
    fn perturbation_shifts_deterministically_and_restores_exact_state() {
        let mut b = builder::Builder::new();
        let x0 = b.column(fixture::bounds(0, 10)).unwrap();
        let x1 = b.column(fixture::bounds(0, 10)).unwrap();
        b.row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::AtMost(10))
            .unwrap();
        let (b, _) = b.objective(fixture::terms([(x0, 2), (x1, 3)])).unwrap();
        let model = Arc::new(b.build());
        let scaling = scale::Scaling::new(&model);
        let mut st = state::State::slack(&model, &scaling);
        let mut bs = basis::Basis::new(&scaling, policy::SimplexPolicy::default());
        let mut cnt = counter::Counters::default();
        let mut dummy_pricing =
            pricing::Pricing::new(st.partition().vars(), policy::PrimalPricing::Auto);
        let mut adapter =
            acceptance::PricingAdapter::new(&mut dummy_pricing, st.partition().vars());
        assert!(
            bs.refactor(&mut st, &scaling, &mut cnt, &mut adapter, None, None)
                .unwrap()
                .is_some()
        );
        bs.recompute_primals(&scaling, &mut st).unwrap();
        let _ = bs.recompute_duals(&mut st, &scaling).unwrap();

        let x0_var: slot::Var = x0.into();
        let s0_var = st
            .partition()
            .basic_at(slot::Position::from_slot(0))
            .unwrap();
        let orig_d0 = st.price().reduced(x0_var).unwrap();
        let orig_s0 = st.primal().value(s0_var).unwrap();

        let mut p1 = perturbation::Perturbation::new(policy::PerturbationPolicy::default());
        for _ in 0..16 {
            p1.record_step(ratio::StepClass::Degenerate);
        }
        assert!(p1.should_activate(phase::PhaseMode::PhaseII));
        let mut p2 = p1;
        let mut st2 = st.clone();

        let mut clk1 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut clk2 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        p1.apply_phase2(&model, &mut st, &bs, &mut clk1).unwrap();
        p2.apply_phase2(&model, &mut st2, &bs, &mut clk2).unwrap();

        assert!(p1.is_active());
        assert_ne!(st.price().reduced(x0_var).unwrap(), orig_d0);
        // Basic s0 = 0 is at its tight owned Lower = 0 with upper = 10, so interior RHS shift moves it > 0.
        assert!(st.primal().value(s0_var).unwrap() > orig_s0);
        assert_eq!(st.price().reduced_slice(), st2.price().reduced_slice());
        assert_eq!(st.primal().values(), st2.primal().values());
        assert_eq!(clk1.spent_sub_ticks(), clk2.spent_sub_ticks());

        // Restoring removes both cost and RHS perturbations cleanly.
        assert!(p1.restore(&mut bs, &scaling, &mut st, &mut clk1).unwrap());
        assert!(!p1.is_active());
        assert!((st.price().reduced(x0_var).unwrap() - orig_d0).abs() < 1e-12);
        assert!((st.primal().value(s0_var).unwrap() - orig_s0).abs() < 1e-12);
    }
}
