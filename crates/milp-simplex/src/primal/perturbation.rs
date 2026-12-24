//! Deterministic primal anti-degeneracy interior RHS perturbation.
//!
//! Tracks sustained zero-step degeneracy via an exponential moving average and applies
//! deterministic `SplitMix64` interior displacements to tight owned basic variables (leaving
//! exact `domain::Domain` boxes and working costs untouched so true dual optimality triggers
//! polish cleanly without false stops, and restoring exact `x_B = B⁻¹(b - Nx_N)` at polish).
//!
//! # References
//!
//! - Philip Wolfe (1963). A technique for resolving degeneracy in linear programming. Journal of the Society for Industrial and Applied Mathematics 11(2):205-211.
//! - Philip E. Gill, Walter Murray, Michael A. Saunders, Margaret H. Wright (1989). A practical anti-cycling procedure for linearly constrained optimization. Mathematical Programming 45(1-3):437-474.
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.

use milp_core::clock;
use milp_core::index::Key as _;

use crate::basis;
use crate::model;
use crate::primal::{phase, ratio};
use crate::state::{self, partition};
use crate::{policy, scale, session, slot};

/// Continuous EWMA degeneracy threshold activating adaptive perturbation.
const DEGENERATE_EWMA_TRIGGER: f64 = 0.65;

/// Minimum degenerate streak score before activating perturbation initially.
const MIN_DEGEN_STREAK: u32 = 16;

/// Smoothing weight `1 / 8` for degeneracy step classification updates.
const EWMA_ALPHA: f64 = 0.125;

/// Upper cap factor on scaled interior RHS shift relative to slack span.
const MAX_SPAN_SHIFT_FRAC: f64 = 0.125;

/// Minimum degenerate streak score required before reactivation after polish.
const REENABLE_DEGEN_STREAK: u32 = 48;

/// Maximum bounded post-polish perturbation reactivation rounds per solve.
const MAX_POLISH_REENTRIES: u8 = 24;

/// Minimum post-polish scale factor so iterative polish shrinks smoothly below feasibility tolerance.
const MIN_POST_POLISH_SCALE: f64 = 0.02;

/// Upper multiplier cap on repeated perturbation scale escalations.
const MAX_SCALE_FACTOR: f64 = 2.0;

/// Minimum span multiple of feasibility tolerance before a basic bound accepts interior shift.
const MIN_ROOM_MULTIPLIER: f64 = 16.0;

/// Minimum primal feasibility tolerance above which interior RHS shifts exceed solve noise.
const MIN_SHIFT_PRIMAL_TOL: f64 = 1.0e-10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PerturbPhase {
    Off,
    Active,
    PolishDisabled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RhsShift {
    None,
    Applied,
}

/// Manages Phase II interior RHS perturbation state across chunk resumes.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Perturbation {
    rule: policy::Perturbation,
    seed: u64,
    phase: PerturbPhase,
    rhs_shift: RhsShift,
    row_rhs_shift: Vec<f64>,
    epoch: u64,
    scale_factor: f64,
    degen_ewma: f64,
    degen_streak: u32,
    polish_reentries: u8,
}

impl Perturbation {
    pub(crate) fn new(policy: policy::PerturbationPolicy) -> Perturbation {
        Perturbation {
            rule: policy.mode,
            seed: policy.seed,
            phase: PerturbPhase::Off,
            rhs_shift: RhsShift::None,
            row_rhs_shift: Vec::new(),
            epoch: 0,
            scale_factor: 1.0,
            degen_ewma: 0.0,
            degen_streak: 0,
            polish_reentries: 0,
        }
    }

    pub(crate) fn begin(&mut self) {
        self.phase = PerturbPhase::Off;
        self.rhs_shift = RhsShift::None;
        self.row_rhs_shift.clear();
        self.epoch = 0;
        self.scale_factor = 1.0;
        self.degen_ewma = 0.0;
        self.degen_streak = 0;
        self.polish_reentries = 0;
    }

    pub(crate) fn set_policy(&mut self, policy: policy::PerturbationPolicy) {
        self.rule = policy.mode;
        self.seed = policy.seed;
    }

    pub(crate) fn is_active(&self) -> bool {
        self.rhs_shift == RhsShift::Applied
    }

    pub(crate) fn row_rhs_shift(&self) -> Option<&[f64]> {
        (self.rhs_shift == RhsShift::Applied).then_some(self.row_rhs_shift.as_slice())
    }

    pub(crate) fn clear_after_unperturbed_rebuild(&mut self) {
        self.rhs_shift = RhsShift::None;
        self.row_rhs_shift.fill(0.0);
        if self.phase == PerturbPhase::Active {
            self.phase = PerturbPhase::Off;
        }
    }

    pub(crate) fn disable_for_polish(&mut self) {
        self.phase = PerturbPhase::PolishDisabled;
    }

    pub(crate) fn record_step(&mut self, class: ratio::StepClass) {
        match class {
            ratio::StepClass::Degenerate => {
                self.degen_streak = self.degen_streak.saturating_add(1);
                self.degen_ewma = (1.0 - EWMA_ALPHA) * self.degen_ewma + EWMA_ALPHA;
            }
            ratio::StepClass::Positive => {
                self.degen_streak = self.degen_streak.saturating_sub(2);
                self.degen_ewma *= 1.0 - EWMA_ALPHA;
            }
        }
    }

    pub(crate) fn allows_primal_shift(&self, primal_tol: f64) -> bool {
        self.rule != policy::Perturbation::Off && primal_tol > MIN_SHIFT_PRIMAL_TOL
    }

    pub(crate) fn should_activate(&self, mode: phase::PhaseMode, primal_tol: f64) -> bool {
        if mode != phase::PhaseMode::PhaseII || primal_tol <= MIN_SHIFT_PRIMAL_TOL {
            return false;
        }
        if self.phase == PerturbPhase::PolishDisabled {
            return self.rule != policy::Perturbation::Off
                && self.polish_reentries < MAX_POLISH_REENTRIES
                && self.degen_streak >= REENABLE_DEGEN_STREAK
                && self.degen_ewma >= DEGENERATE_EWMA_TRIGGER;
        }
        match self.rule {
            policy::Perturbation::Off => false,
            policy::Perturbation::On => self.phase == PerturbPhase::Off,
            policy::Perturbation::Auto => {
                if self.phase == PerturbPhase::Off {
                    self.degen_streak >= MIN_DEGEN_STREAK
                        && self.degen_ewma >= DEGENERATE_EWMA_TRIGGER
                } else {
                    self.polish_reentries == 0
                        && self.scale_factor < MAX_SCALE_FACTOR
                        && self.degen_streak >= REENABLE_DEGEN_STREAK
                        && self.degen_ewma >= DEGENERATE_EWMA_TRIGGER
                }
            }
        }
    }

    /// Applies deterministic tight basic interior shifts (`domain::Domain` and costs unmodified).
    pub(crate) fn apply_phase2(
        &mut self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &mut state::State,
        basis: &basis::Basis,
        clock: &mut clock::DetClock,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"primal_perturbation::apply_phase2",
        };
        let prev_scale_escalation = self.phase == PerturbPhase::Active
            && self.polish_reentries == 0
            && self.scale_factor < MAX_SCALE_FACTOR;
        if prev_scale_escalation {
            self.scale_factor = (self.scale_factor * 2.0).min(MAX_SCALE_FACTOR);
        }
        self.epoch = self.epoch.saturating_add(1);
        self.phase = PerturbPhase::Active;
        self.degen_streak = 0;

        let tolerances = basis.tolerances();
        let primal_tol = tolerances.numerical.feasibility.primal;
        let vars = state.partition().vars();
        let rows = scaling.rows() as usize;
        let structurals = scaling.structurals() as usize;
        let by_col = scaling.by_column();
        if self.row_rhs_shift.len() < rows {
            self.row_rhs_shift.resize(rows, 0.0);
        }
        let mut scan_ops = 0_u64;
        for slot in 0..vars {
            scan_ops = scan_ops.saturating_add(1);
            let var = slot::Var::from_slot(slot);
            if state.domain().fixed(var)? || state.rows().saved(var).is_some() {
                continue;
            }
            if !matches!(state.partition().status(var)?, partition::Status::Basic(_)) {
                continue;
            }
            let steering = phase::effective_steering(model, state.domain(), var);
            let (low, up) = state.domain().get(var)?;
            let owned_low = !steering.lower.is_steering() && low.is_finite();
            let owned_up = !steering.upper.is_steering() && up.is_finite();
            if !owned_low && !owned_up {
                continue;
            }
            let span = up - low;
            if span.is_finite() && span <= MIN_ROOM_MULTIPLIER * primal_tol {
                continue;
            }
            let u = unit_interval(self.seed, self.epoch, slot);
            let x = state.primal().value(var)?;
            let max_shift = if span.is_finite() {
                span * MAX_SPAN_SHIFT_FRAC
            } else {
                f64::INFINITY
            };
            let shift = (primal_tol * (0.2 + 0.2 * u) * self.scale_factor).min(max_shift);
            let applied = if owned_low && x - low <= primal_tol {
                let target = ((low - x).max(0.0) + shift).min(max_shift);
                if up.is_finite() && x + target >= up - primal_tol {
                    0.0
                } else {
                    target
                }
            } else if owned_up && up - x <= primal_tol {
                let target = ((x - up).max(0.0) + shift).min(max_shift);
                if low.is_finite() && x - target <= low + primal_tol {
                    0.0
                } else {
                    -target
                }
            } else {
                0.0
            };
            if applied != 0.0 {
                state.primal_mut().add(var, applied)?;
                let idx = slot as usize;
                if idx < structurals {
                    let (col_rows, col_vals) = by_col.line_slices(slot).ok_or(missing)?;
                    for (&row, &entry) in col_rows.iter().zip(col_vals) {
                        *self.row_rhs_shift.get_mut(row.slot()).ok_or(missing)? += entry * applied;
                    }
                } else {
                    let row_slot = idx.saturating_sub(structurals);
                    *self.row_rhs_shift.get_mut(row_slot).ok_or(missing)? -= applied;
                }
                self.rhs_shift = RhsShift::Applied;
            }
        }
        clock.record(clock::CounterFamily::Scan, scan_ops);
        clock.record(clock::CounterFamily::Update, scan_ops);
        if self.phase != PerturbPhase::Active {
            return Err(missing);
        }
        Ok(())
    }

    /// Removes active RHS perturbations and recomputes exact `x_B = B⁻¹(b - N x_N)` when factored.
    pub(crate) fn restore(
        &mut self,
        basis: &mut basis::Basis,
        scaling: &scale::Scaling,
        state: &mut state::State,
        clock: &mut clock::DetClock,
    ) -> Result<bool, session::InvariantError> {
        let changed = self.restore_inner(basis, scaling, state, clock)?;
        if changed {
            self.polish_reentries = self.polish_reentries.saturating_add(1);
            self.scale_factor = (self.scale_factor * 0.5).max(MIN_POST_POLISH_SCALE);
        }
        self.phase = PerturbPhase::PolishDisabled;
        Ok(changed)
    }

    /// Temporarily removes active shifts on a refactor boundary without disabling perturbation.
    pub(crate) fn restore_temporary(
        &mut self,
        basis: &mut basis::Basis,
        scaling: &scale::Scaling,
        state: &mut state::State,
        clock: &mut clock::DetClock,
    ) -> Result<bool, session::InvariantError> {
        let changed = self.restore_inner(basis, scaling, state, clock)?;
        if self.phase == PerturbPhase::Active {
            self.phase = PerturbPhase::Off;
        }
        Ok(changed)
    }

    fn restore_inner(
        &mut self,
        basis: &mut basis::Basis,
        scaling: &scale::Scaling,
        state: &mut state::State,
        clock: &mut clock::DetClock,
    ) -> Result<bool, session::InvariantError> {
        if self.rhs_shift != RhsShift::Applied {
            return Ok(false);
        }
        self.rhs_shift = RhsShift::None;
        self.row_rhs_shift.fill(0.0);
        if basis.inverse().status() == basis::inverse::Status::Factored {
            basis.recompute_primals(scaling, state)?;
        }
        clock.record(
            clock::CounterFamily::Scan,
            u64::from(state.partition().vars()),
        );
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
    use milp_core::index::Key as _;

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
        assert!(p1.should_activate(phase::PhaseMode::PhaseII, 1.0e-7));
        let mut p2 = p1.clone();
        let mut st2 = st.clone();

        let mut clk1 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut clk2 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        p1.apply_phase2(&model, &scaling, &mut st, &bs, &mut clk1)
            .unwrap();
        p2.apply_phase2(&model, &scaling, &mut st2, &bs, &mut clk2)
            .unwrap();

        assert!(p1.is_active());
        // Basic s0 = 0 is at its tight owned Lower = 0 with upper = 10, so interior RHS shift moves it > 0.
        assert!(st.primal().value(s0_var).unwrap() > orig_s0);
        assert_eq!(p1, p2);
        assert_eq!(st.primal().values(), st2.primal().values());
        assert_eq!(clk1.spent_sub_ticks(), clk2.spent_sub_ticks());

        // Restoring removes RHS perturbation cleanly.
        assert!(p1.restore(&mut bs, &scaling, &mut st, &mut clk1).unwrap());
        assert!(!p1.is_active());
        assert!((st.price().reduced(x0_var).unwrap() - orig_d0).abs() < 1e-12);
        assert!((st.primal().value(s0_var).unwrap() - orig_s0).abs() < 1e-12);
    }

    #[test]
    fn one_sided_bounds_tol_guard_and_scale_cap_behave_consistently() {
        let mut b = builder::Builder::new();
        let x0 = b.column(fixture::bounds(0, 10)).unwrap();
        // One-sided AtLeast(0) gives the row logical variable owned lower bound 0 and steered +inf upper bound.
        let r0 = b
            .row(fixture::terms([(x0, 1)]), row::Range::AtLeast(0))
            .unwrap();
        let (b, _) = b.objective(fixture::terms([(x0, 1)])).unwrap();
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
        let s0 = scaling.logical_of(r0.into()).unwrap();
        assert_eq!(st.primal().value(s0).unwrap(), 0.0);

        let mut p = perturbation::Perturbation::new(policy::PerturbationPolicy::default());
        assert!(p.allows_primal_shift(1.0e-7));
        assert!(!p.allows_primal_shift(1.0e-13));
        for _ in 0..16 {
            p.record_step(ratio::StepClass::Degenerate);
        }
        assert!(!p.should_activate(phase::PhaseMode::PhaseII, 1.0e-13));
        assert!(p.should_activate(phase::PhaseMode::PhaseII, 1.0e-7));

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        p.apply_phase2(&model, &scaling, &mut st, &bs, &mut clk)
            .unwrap();
        let shifted_s0 = st.primal().value(s0).unwrap();
        assert!(
            shifted_s0 > 0.0,
            "one-sided [0, +inf) basic logical should shift strictly interior: {shifted_s0}"
        );
        let shift = p.row_rhs_shift().unwrap().to_vec();
        bs.recompute_primals_shifted(&scaling, &mut st, &shift)
            .unwrap();
        assert!((st.primal().value(s0).unwrap() - shifted_s0).abs() < 1e-14);

        // Escalating active perturbation saturates smoothly at MAX_SCALE_FACTOR without unbounded growth.
        for _ in 0..48 {
            p.record_step(ratio::StepClass::Degenerate);
        }
        assert!(p.should_activate(phase::PhaseMode::PhaseII, 1.0e-7));
        p.apply_phase2(&model, &scaling, &mut st, &bs, &mut clk)
            .unwrap();
        assert!(p.scale_factor <= perturbation::MAX_SCALE_FACTOR);
        for _ in 0..48 {
            p.record_step(ratio::StepClass::Degenerate);
        }
        assert!(!p.should_activate(phase::PhaseMode::PhaseII, 1.0e-7));
    }
}
