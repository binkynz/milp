//! Generic prefix-deterministic multi-arm empirical crossover selector.
//!
//! Tracks per-arm scaled-integer exponentially weighted moving average (EWMA) work per step in
//! deterministic work units (`touched + scanned_entries`), explores alternative arms via bounded
//! probes with exponential hold backoff, and requires a configurable hysteresis margin
//! (`margin_num / margin_den`) before switching arms, breaking ties by canonical arm slot.
//!
//! # References
//!
//! - Peter Auer, Nicolò Cesa-Bianchi, Yoav Freund, Robert E. Schapire (2002). The nonstochastic
//!   multiarmed bandit problem. SIAM Journal on Computing 32(1):48-77.
//! - J. A. J. Hall, K. I. M. McKinnon (2005). Hyper-sparsity in the revised simplex method and
//!   how to exploit it. Computational Optimization and Applications 32(3):259-283.

use std::cmp::Ordering;
use std::fmt;

use crate::dual::pricing;
use crate::factor::route;

/// Opaque snapshot of an [`Engine`](crate::engine::Engine)'s empirical crossover selectors.
///
/// Captures the active arm, phase, hold backoff, and EWMA work statistics across all internal
/// crossover controllers (factor solve traversal routes, DSE/Devex pricing mode, and CHUZR
/// selection regime). Captured via
/// [`Engine::crossover_snapshot`](crate::engine::Engine::crossover_snapshot) and restored via
/// [`Engine::restore_crossover`](crate::engine::Engine::restore_crossover) to preserve learned
/// selector state across lexicographic objective levels or engine rebuilds.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineSnapshot {
    route: route::Snapshot,
    pricing: pricing::CrossoverSnapshot,
}

impl EngineSnapshot {
    pub(crate) fn new(
        route: route::Snapshot,
        pricing: pricing::CrossoverSnapshot,
    ) -> EngineSnapshot {
        EngineSnapshot { route, pricing }
    }

    pub(crate) fn route(&self) -> &route::Snapshot {
        &self.route
    }

    pub(crate) fn pricing(&self) -> &pricing::CrossoverSnapshot {
        &self.pricing
    }
}

/// Maximum number of candidate arms supported by a [`Crossover`] instance.
pub(crate) const MAX_ARMS: usize = 4;

// Fixed-point rate multiplier preserving sub-unit resolution in integer EWMA work per step.
const RATE_SCALE: u64 = 256;

/// Discrete algorithm arm selectable by a [`Crossover`] controller.
pub(crate) trait Arm: Copy + Eq + Ord + fmt::Debug + 'static {
    /// All arms in canonical slot order (`arm.slot() == index`).
    const ALL: &'static [Self];

    /// Zero-based canonical slot index in `0..Self::ALL.len()`.
    fn slot(self) -> usize;
}

/// Static tuning specification for a [`Crossover`] selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Spec {
    /// Number of steps collected when seeding the initial arm or probing a candidate arm.
    pub(crate) probe_steps: u32,
    /// Initial number of steps to hold the incumbent arm before probing an alternative.
    pub(crate) hold_steps: u32,
    /// Maximum backed-off hold duration in steps after unsuccessful probes.
    pub(crate) max_hold_steps: u32,
    /// Integer EWMA shift (`alpha = 1 / 2^ewma_shift`).
    pub(crate) ewma_shift: u8,
    /// Hysteresis numerator: candidate must satisfy `cand * margin_den < inc * margin_num`.
    pub(crate) margin_num: u64,
    /// Hysteresis denominator.
    pub(crate) margin_den: u64,
}

impl Spec {
    fn backed_off(self, shifts: u8) -> u32 {
        let mul = 1_u32
            .checked_shl(u32::from(shifts.min(30)))
            .unwrap_or(u32::MAX);
        self.hold_steps
            .saturating_mul(mul)
            .min(self.max_hold_steps.max(self.hold_steps))
    }
}

/// Current lifecycle phase of a [`Crossover`] controller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase<A: Arm> {
    /// Collecting baseline work statistics for the seeded initial arm.
    Seed(A),
    /// Temporarily running `candidate` for `remaining` steps to refresh its EWMA work rate.
    Probe { candidate: A, remaining: u32 },
    /// Running the `active` incumbent for `countdown` steps before the next probe.
    Hold {
        active: A,
        shifts: u8,
        countdown: u32,
    },
}

/// Deterministic work observation recorded after executing one or more steps of an arm.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Observation {
    /// Deterministic work units spent (`touched + scanned_entries`).
    pub(crate) work: u64,
    /// Number of steps / decisions covered by `work` (clamped to at least `1`).
    pub(crate) steps: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ArmStats {
    ewma: u64,
    observations: u64,
}

impl ArmStats {
    fn record(&mut self, obs: Observation, ewma_shift: u8) {
        let steps = u64::from(obs.steps.max(1));
        let sample = obs.work.saturating_mul(RATE_SCALE) / steps;
        if self.observations == 0 {
            self.ewma = sample;
            self.observations = 1;
            return;
        }
        let shift = u32::from(ewma_shift.min(16));
        let den = 1_u128 << shift;
        let blended = (u128::from(self.ewma).saturating_mul(den - 1))
            .saturating_add(u128::from(sample))
            / den;
        self.ewma = u64::try_from(blended).unwrap_or(u64::MAX);
        self.observations = self.observations.saturating_add(1);
    }
}

/// Persistent arm statistics and incumbent state for a [`Crossover`] controller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct State<A: Arm> {
    incumbent: A,
    hold_shifts: u8,
    probe_cursor: u8,
    arms: [ArmStats; MAX_ARMS],
}

impl<A: Arm> State<A> {
    fn new(initial: A) -> State<A> {
        State {
            incumbent: initial,
            hold_shifts: 0,
            probe_cursor: 0,
            arms: [ArmStats::default(); MAX_ARMS],
        }
    }

    #[cfg(test)]
    pub(crate) fn incumbent(&self) -> A {
        self.incumbent
    }

    pub(crate) fn ewma(&self, arm: A) -> u64 {
        self.arms.get(arm.slot()).map_or(0, |stats| stats.ewma)
    }

    pub(crate) fn observations(&self, arm: A) -> u64 {
        self.arms
            .get(arm.slot())
            .map_or(0, |stats| stats.observations)
    }

    fn record(&mut self, arm: A, obs: Observation, ewma_shift: u8) {
        if let Some(stats) = self.arms.get_mut(arm.slot()) {
            stats.record(obs, ewma_shift);
        }
    }

    fn next_candidate(&mut self, active: A) -> Option<A> {
        let all = A::ALL;
        let len = all.len();
        if len <= 1 {
            return None;
        }
        // Scan round-robin from `probe_cursor`, preferring zero-observation arms first while
        // always advancing `probe_cursor` so a deferred probe never starves the remaining arms.
        let start = usize::from(self.probe_cursor) % len;
        let unseen = (0..len).find_map(|offset| {
            let idx = (start + offset) % len;
            all.get(idx)
                .copied()
                .filter(|&arm| arm != active && self.observations(arm) == 0)
                .map(|arm| (idx, arm))
        });
        let picked = unseen.or_else(|| {
            (0..len).find_map(|offset| {
                let idx = (start + offset) % len;
                all.get(idx)
                    .copied()
                    .filter(|&arm| arm != active)
                    .map(|arm| (idx, arm))
            })
        });
        if let Some((idx, cand)) = picked {
            self.probe_cursor = u8::try_from((idx + 1) % len).unwrap_or(0);
            Some(cand)
        } else {
            None
        }
    }
}

/// Prefix-deterministic empirical selector balancing exploration probes against steady-state holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Crossover<A: Arm> {
    spec: Spec,
    phase: Phase<A>,
    state: State<A>,
}

impl<A: Arm> Crossover<A> {
    /// Creates a new selector seeded on `initial`.
    pub(crate) fn new(spec: Spec, initial: A) -> Crossover<A> {
        Crossover {
            spec,
            phase: Phase::Seed(initial),
            state: State::new(initial),
        }
    }

    /// Returns the arm currently selected for execution.
    pub(crate) fn active(&self) -> A {
        match self.phase {
            Phase::Seed(arm) => arm,
            Phase::Probe { candidate, .. } => candidate,
            Phase::Hold { active, .. } => active,
        }
    }

    /// Returns the current steady-state incumbent arm.
    #[cfg(test)]
    pub(crate) fn incumbent(&self) -> A {
        self.state.incumbent()
    }

    /// Returns the current phase.
    pub(crate) fn phase(&self) -> Phase<A> {
        self.phase
    }

    /// Reseeds the controller onto `arm` while keeping accumulated per-arm EWMA history.
    pub(crate) fn reseed(&mut self, arm: A) {
        self.state.incumbent = arm;
        self.state.hold_shifts = 0;
        self.phase = Phase::Seed(arm);
    }

    /// Cancels a pending probe before execution and backs off the incumbent hold countdown.
    pub(crate) fn defer_probe(&mut self) {
        if matches!(self.phase, Phase::Probe { .. }) {
            let next_shifts = self.state.hold_shifts.saturating_add(1).min(16);
            self.state.hold_shifts = next_shifts;
            self.enter_hold_or_probe(self.state.incumbent, next_shifts);
        }
    }

    /// Records `obs` against the currently active arm and advances the phase machine.
    #[cfg(test)]
    pub(crate) fn observe(&mut self, obs: Observation) -> A {
        let active = self.active();
        self.observe_arm(active, obs)
    }

    /// Records `obs` against `executed`, advancing the phase machine.
    ///
    /// If `executed != self.active()` during a probe (for example, when an input precondition forces
    /// a fallback arm), the probe is aborted cleanly without corrupting the probed arm's EWMA.
    pub(crate) fn observe_arm(&mut self, executed: A, obs: Observation) -> A {
        self.state.record(executed, obs, self.spec.ewma_shift);
        match self.phase {
            Phase::Seed(arm) => {
                if self.state.observations(arm) >= u64::from(self.spec.probe_steps.max(1)) {
                    self.state.incumbent = arm;
                    self.state.hold_shifts = 0;
                    self.enter_hold_or_probe(arm, 0);
                }
            }
            Phase::Hold {
                active,
                shifts,
                countdown,
            } => {
                let remaining = countdown.saturating_sub(1);
                if remaining > 0 {
                    self.phase = Phase::Hold {
                        active,
                        shifts,
                        countdown: remaining,
                    };
                } else {
                    self.start_probe(active, shifts);
                }
            }
            Phase::Probe {
                candidate,
                remaining,
            } => {
                if executed != candidate {
                    self.enter_hold_or_probe(self.state.incumbent, self.state.hold_shifts);
                    return self.active();
                }
                let next_rem = remaining.saturating_sub(1);
                if next_rem > 0 {
                    self.phase = Phase::Probe {
                        candidate,
                        remaining: next_rem,
                    };
                } else {
                    self.finish_probe(candidate);
                }
            }
        }
        self.active()
    }

    fn enter_hold_or_probe(&mut self, active: A, shifts: u8) {
        if self.spec.hold_steps == 0 {
            self.start_probe(active, shifts);
            return;
        }
        let countdown = self.spec.backed_off(shifts).max(1);
        self.phase = Phase::Hold {
            active,
            shifts,
            countdown,
        };
    }

    fn start_probe(&mut self, active: A, shifts: u8) {
        if let Some(candidate) = self.state.next_candidate(active) {
            self.phase = Phase::Probe {
                candidate,
                remaining: self.spec.probe_steps.max(1),
            };
        } else {
            let countdown = self.spec.backed_off(shifts).max(1);
            self.phase = Phase::Hold {
                active,
                shifts,
                countdown,
            };
        }
    }

    fn finish_probe(&mut self, candidate: A) {
        let incumbent = self.state.incumbent;
        let cand_ewma = self.state.ewma(candidate);
        let inc_ewma = self.state.ewma(incumbent);
        if beats(
            cand_ewma,
            inc_ewma,
            candidate.slot(),
            incumbent.slot(),
            self.spec,
        ) {
            self.state.incumbent = candidate;
            self.state.hold_shifts = 0;
            self.enter_hold_or_probe(candidate, 0);
        } else {
            let next_shifts = self.state.hold_shifts.saturating_add(1).min(16);
            self.state.hold_shifts = next_shifts;
            self.enter_hold_or_probe(incumbent, next_shifts);
        }
    }
}

fn beats(cand_ewma: u64, inc_ewma: u64, cand_slot: usize, inc_slot: usize, spec: Spec) -> bool {
    let den = u128::from(spec.margin_den.max(1));
    let num = u128::from(spec.margin_num);
    let lhs = u128::from(cand_ewma).saturating_mul(den);
    let rhs = u128::from(inc_ewma).saturating_mul(num);
    match lhs.cmp(&rhs) {
        Ordering::Less => true,
        Ordering::Equal => spec.margin_num >= spec.margin_den.max(1) && cand_slot < inc_slot,
        Ordering::Greater => false,
    }
}

#[cfg(test)]
mod tests {
    use crate::engine::crossover;

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    enum TestArm {
        Fast,
        Medium,
        Slow,
    }

    impl crossover::Arm for TestArm {
        const ALL: &'static [Self] = &[TestArm::Fast, TestArm::Medium, TestArm::Slow];

        fn slot(self) -> usize {
            match self {
                TestArm::Fast => 0,
                TestArm::Medium => 1,
                TestArm::Slow => 2,
            }
        }
    }

    fn spec() -> crossover::Spec {
        crossover::Spec {
            probe_steps: 4,
            hold_steps: 8,
            max_hold_steps: 64,
            ewma_shift: 2,
            margin_num: 85,
            margin_den: 100,
        }
    }

    fn work_for(arm: TestArm) -> u64 {
        match arm {
            TestArm::Fast => 20,
            TestArm::Medium => 60,
            TestArm::Slow => 200,
        }
    }

    #[test]
    fn converges_to_cheapest_arm_and_backs_off_losing_probes() {
        let mut ctrl = crossover::Crossover::new(spec(), TestArm::Slow);
        assert_eq!(ctrl.phase(), crossover::Phase::Seed(TestArm::Slow));

        for _ in 0..4 {
            let active = ctrl.active();
            ctrl.observe(crossover::Observation {
                work: work_for(active),
                steps: 1,
            });
        }
        assert_eq!(
            ctrl.phase(),
            crossover::Phase::Hold {
                active: TestArm::Slow,
                shifts: 0,
                countdown: 8,
            }
        );

        for _ in 0..8 {
            let active = ctrl.active();
            ctrl.observe(crossover::Observation {
                work: work_for(active),
                steps: 1,
            });
        }
        assert_eq!(
            ctrl.phase(),
            crossover::Phase::Probe {
                candidate: TestArm::Fast,
                remaining: 4,
            }
        );

        for _ in 0..4 {
            let active = ctrl.active();
            ctrl.observe(crossover::Observation {
                work: work_for(active),
                steps: 1,
            });
        }
        assert_eq!(ctrl.incumbent(), TestArm::Fast);
        assert_eq!(
            ctrl.phase(),
            crossover::Phase::Hold {
                active: TestArm::Fast,
                shifts: 0,
                countdown: 8,
            }
        );

        // Hold expires and probes Medium (unseen); Medium loses and hold backs off (shifts = 1, 16).
        for _ in 0..12 {
            let active = ctrl.active();
            ctrl.observe(crossover::Observation {
                work: work_for(active),
                steps: 1,
            });
        }
        assert_eq!(ctrl.incumbent(), TestArm::Fast);
        assert_eq!(
            ctrl.phase(),
            crossover::Phase::Hold {
                active: TestArm::Fast,
                shifts: 1,
                countdown: 16,
            }
        );
    }

    #[test]
    fn hysteresis_prevents_switching_within_margin_and_canonical_slot_breaks_zero_margin_ties() {
        let mut ctrl = crossover::Crossover::new(spec(), TestArm::Medium);
        // Seed Medium at work 100.
        for _ in 0..4 {
            ctrl.observe(crossover::Observation {
                work: 100,
                steps: 1,
            });
        }
        // Hold 8 steps at 100, then Probe Fast for 4 steps at 90 (only 10% better < 15% margin).
        for _ in 0..8 {
            ctrl.observe(crossover::Observation {
                work: 100,
                steps: 1,
            });
        }
        assert_eq!(
            ctrl.phase(),
            crossover::Phase::Probe {
                candidate: TestArm::Fast,
                remaining: 4,
            }
        );
        for _ in 0..4 {
            ctrl.observe(crossover::Observation { work: 90, steps: 1 });
        }
        assert_eq!(ctrl.incumbent(), TestArm::Medium);

        // With 1:1 margin, exact tie switches to lower canonical slot (Fast slot 0 < Medium slot 1).
        let zero_margin = crossover::Spec {
            margin_num: 1,
            margin_den: 1,
            ..spec()
        };
        let mut tie_ctrl = crossover::Crossover::new(zero_margin, TestArm::Medium);
        for _ in 0..12 {
            tie_ctrl.observe(crossover::Observation { work: 50, steps: 1 });
        }
        for _ in 0..4 {
            tie_ctrl.observe(crossover::Observation { work: 50, steps: 1 });
        }
        assert_eq!(tie_ctrl.incumbent(), TestArm::Fast);
    }

    #[test]
    fn strict_prefix_identical_across_horizons() {
        let run = |steps: usize| {
            let mut ctrl = crossover::Crossover::new(spec(), TestArm::Medium);
            let mut trace = Vec::with_capacity(steps);
            for step in 0..steps {
                let active = ctrl.active();
                let work = if step < 40 {
                    match active {
                        TestArm::Fast => 80,
                        TestArm::Medium => 30,
                        TestArm::Slow => 120,
                    }
                } else {
                    match active {
                        TestArm::Fast => 15,
                        TestArm::Medium => 60,
                        TestArm::Slow => 120,
                    }
                };
                ctrl.observe(crossover::Observation { work, steps: 1 });
                trace.push((active, ctrl.phase()));
            }
            trace
        };

        let short = run(32);
        let long = run(256);
        assert_eq!(Some(short.as_slice()), long.get(..32));
    }
}
