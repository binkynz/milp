//! `lp_partial_budget` harness: LP solves stopped at arbitrary work caps.
//!
//! Whatever the cap, a settled status must agree with an independently verified full solve, every
//! exact bound must be valid for the true optimum, and a run that settled below its cap must be
//! reproduced exactly under twice that cap.

use std::sync::Arc;

use num_rational::BigRational;

use milp::{lp, options};
use milp_core::problem::{builder, column, constraint, objective, scalar};
use milp_core::{clock, domain, problem};
use milp_exact::number;
use milp_model::lp_bridge::session;
use milp_model::policy;
use milp_simplex::{bound, session as simplex_session, solve};

type Check = Result<(), String>;

const CAPS: usize = 4;
/// Reach of the finite stand-in for an open side.
const BOX: i64 = 1 << 20;

/// Structure-aware input: an LP, the caps to stop it at, and how to solve it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuzzLpBudget {
    /// LP under test.
    pub lp: crate::harness::FuzzLp,
    /// Work caps in clock sub-ticks, one solve each.
    pub caps: [u64; CAPS],
    /// Method, presolve, scaling, dual reporting, shrinking, and boxing selectors.
    pub flags: u8,
    /// Bound evaluation, tightening, cutoff, and pivot limit selectors for the bridge.
    pub bridge_flags: u8,
    /// Raw objective cutoff, and pivot limit source, when selected by `bridge_flags`.
    pub cutoff: i8,
}

impl FuzzLpBudget {
    /// Decodes an input; the LP takes every byte after the fixed-size header.
    #[must_use]
    pub fn decode(data: &[u8]) -> Option<Self> {
        let mut u = crate::harness::ByteUnstructured::new(data);
        let flags = u.next_u8();
        let bridge_flags = u.next_u8();
        let cutoff = u.next_i8();
        let caps = std::array::from_fn(|_| {
            let tag = u.next_u8();
            let raw = u64::from(u16::from_le_bytes([u.next_u8(), u.next_u8()]));
            match tag % 4 {
                0 => raw % 1_024,
                1 => raw % 16_384,
                2 => raw,
                _ => raw * 16,
            }
        });
        let mut lp = crate::harness::FuzzLp::decode(u.data)?;
        if flags & 0x40 != 0 {
            shrink(&mut lp);
        }
        if flags & 0x80 != 0 {
            for bound in &mut lp.bounds {
                *bound = boxed(*bound);
            }
        }

        Some(Self {
            lp,
            caps,
            flags,
            bridge_flags,
            cutoff,
        })
    }

    const fn facade_options(&self) -> FacadeModes {
        FacadeModes {
            method: match self.flags & 3 {
                0 => lp::LpMethod::Dual,
                1 => lp::LpMethod::Primal,
                2 => lp::LpMethod::Sifting,
                _ => lp::LpMethod::Auto,
            },
            presolve: match (self.flags >> 2) & 3 {
                0 | 1 => lp::LpPresolve::Off,
                2 => lp::LpPresolve::Auto,
                _ => lp::LpPresolve::Force,
            },
            scaling: if self.flags & 0x10 == 0 {
                lp::LpScaling::Equilibrated
            } else {
                lp::LpScaling::None
            },
            duals: if self.flags & 0x20 == 0 {
                lp::LpDuals::Report
            } else {
                lp::LpDuals::Skip
            },
        }
    }
}

/// Brings every number near zero, where dual ratios tie and bounds stay within exact widths; most
/// decoded integers saturate instead.
fn shrink(lp: &mut crate::harness::FuzzLp) {
    let side = |v: i64| v % 64;
    for bound in &mut lp.bounds {
        *bound = match *bound {
            crate::harness::FuzzLpBound::Bounded { lower, upper } => {
                let lower = side(lower);
                let width = upper.saturating_sub(lower).rem_euclid(16);
                crate::harness::FuzzLpBound::Bounded {
                    lower,
                    upper: lower + width,
                }
            }
            crate::harness::FuzzLpBound::AtLeast(lower) => {
                crate::harness::FuzzLpBound::AtLeast(side(lower))
            }
            crate::harness::FuzzLpBound::AtMost(upper) => {
                crate::harness::FuzzLpBound::AtMost(side(upper))
            }
            crate::harness::FuzzLpBound::Free => crate::harness::FuzzLpBound::Free,
        };
    }
    for row in &mut lp.rows {
        for (_, coeff) in &mut row.terms {
            *coeff %= 10;
        }
        row.terms.retain(|&(_, coeff)| coeff != 0);
        row.range = match row.range {
            domain::Range::AtMost(upper) => domain::Range::AtMost(side(upper)),
            domain::Range::AtLeast(lower) => domain::Range::AtLeast(side(lower)),
            domain::Range::Equal(value) => domain::Range::Equal(side(value)),
            domain::Range::Between(bounds) => {
                let (a, b) = (side(bounds.lower()), side(bounds.upper()));
                domain::Range::between(a.min(b), a.max(b)).unwrap_or(domain::Range::Equal(a))
            }
        };
    }
    for cost in &mut lp.costs {
        *cost %= 10;
    }
}

const fn boxed(bound: crate::harness::FuzzLpBound) -> crate::harness::FuzzLpBound {
    let (lower, upper) = match bound {
        crate::harness::FuzzLpBound::Bounded { lower, upper } => (lower, upper),
        crate::harness::FuzzLpBound::AtLeast(lower) => (lower, lower.saturating_add(BOX)),
        crate::harness::FuzzLpBound::AtMost(upper) => (upper.saturating_sub(BOX), upper),
        crate::harness::FuzzLpBound::Free => (-BOX, BOX),
    };
    crate::harness::FuzzLpBound::Bounded { lower, upper }
}

#[derive(Clone, Copy)]
struct FacadeModes {
    method: lp::LpMethod,
    presolve: lp::LpPresolve,
    scaling: lp::LpScaling,
    duals: lp::LpDuals,
}

impl FacadeModes {
    fn options(self) -> lp::LpOptions {
        lp::LpOptions::new()
            .with_pivot_limit(10_000)
            .with_method(self.method)
            .with_presolve(self.presolve)
            .with_scaling(self.scaling)
            .with_duals(self.duals)
    }

    fn capped(self, work_units: u64) -> Result<lp::LpOptions, String> {
        let limit = options::WorkUnits::new(work_units).map_err(|e| e.to_string())?;
        Ok(self.options().with_work_limit(limit))
    }
}

/// Independently verified answer of the uncapped solve.
#[derive(Debug)]
enum Truth {
    Optimal(BigRational),
    Infeasible,
    Unbounded,
    /// The reference solve did not settle.
    Unknown,
}

/// What the inputs exercised, so that the tests notice a harness that skips everything.
#[derive(Clone, Copy, Debug, Default)]
struct Coverage {
    /// Facade solves stopped by their cap.
    facade_stops: u32,
    /// Bridge solves stopped by their cap.
    bridge_stops: u32,
    /// Exact bounds read from stopped solves and compared with a known optimum.
    partial_bounds: u32,
    /// Shifted bounds taken straight after an evaluation cut short.
    shifts: u32,
    /// Runs reproduced under twice their cap.
    replays: u32,
}

/// Fuzz target 9 (`lp_partial_budget`): exact soundness and prefix determinism of capped LP solves.
pub fn check_lp_partial_budget(data: &[u8]) -> Result<(), crate::harness::FuzzFailure> {
    FuzzLpBudget::decode(data).map_or(Ok(()), |spec| verify_lp_budget_spec(&spec))
}

/// Runs the capped-solve checks directly on [`FuzzLpBudget`].
pub fn verify_lp_budget_spec(spec: &FuzzLpBudget) -> Result<(), crate::harness::FuzzFailure> {
    run(spec, &mut Coverage::default())
}

fn run(spec: &FuzzLpBudget, seen: &mut Coverage) -> Result<(), crate::harness::FuzzFailure> {
    let Some(mut reference) = crate::harness::LpFixture::build(&spec.lp)? else {
        return Ok(());
    };
    let truth = solve_reference(&mut reference).map_err(crate::harness::FuzzFailure::LpBudget)?;
    check_facade(spec, &truth, seen)?;
    check_bridge(spec, &truth, seen).map_err(crate::harness::FuzzFailure::LpBudget)
}

fn solve_reference(fixture: &mut crate::harness::LpFixture) -> Result<Truth, String> {
    let sol = fixture
        .solver
        .solve_with(&lp::LpOptions::new().with_pivot_limit(10_000))
        .map_err(|e| format!("reference solve error: {e}"))?;
    fixture.verify(&sol)?;

    Ok(match sol.status() {
        lp::Status::Optimal => Truth::Optimal(
            sol.objective()
                .ok_or("optimal reference has no objective")?
                .to_big(),
        ),
        lp::Status::Infeasible => Truth::Infeasible,
        lp::Status::Unbounded => Truth::Unbounded,
        _ => Truth::Unknown,
    })
}

/// Checks that `bound`, in original units, does not cut off the true optimum.
fn check_bound(sense: crate::harness::FuzzSense, truth: &Truth, bound: &BigRational) -> Check {
    let sound = match truth {
        Truth::Optimal(opt) => sense.admits(bound, opt),
        Truth::Unbounded => false,
        Truth::Infeasible | Truth::Unknown => true,
    };
    if sound {
        Ok(())
    } else {
        Err(format!("{sense:?} bound {bound} contradicts {truth:?}"))
    }
}

fn check_facade_solution(
    fixture: &crate::harness::LpFixture,
    sense: crate::harness::FuzzSense,
    modes: FacadeModes,
    truth: &Truth,
    sol: &lp::LpSolution,
) -> Check {
    // Presolve may prove infeasibility without a proof over the declared rows.
    let unproven = sol.status() == lp::Status::Infeasible
        && sol.farkas().is_none()
        && modes.presolve != lp::LpPresolve::Off;
    if !unproven {
        fixture.verify(sol)?;
    }
    let agrees = match (sol.status(), truth) {
        (lp::Status::Unsolved, _) | (_, Truth::Unknown) => true,
        (lp::Status::Optimal, Truth::Optimal(opt)) => {
            sol.objective().is_some_and(|obj| obj.to_big() == *opt)
        }
        (lp::Status::Infeasible, Truth::Infeasible) | (lp::Status::Unbounded, Truth::Unbounded) => {
            true
        }
        _ => false,
    };
    if !agrees {
        return Err(format!(
            "{:?} with objective {:?} contradicts {truth:?}",
            sol.status(),
            sol.objective()
        ));
    }
    sol.safe_dual_bound()
        .map_or(Ok(()), |bound| check_bound(sense, truth, &bound.to_big()))
}

fn check_facade(
    spec: &FuzzLpBudget,
    truth: &Truth,
    seen: &mut Coverage,
) -> Result<(), crate::harness::FuzzFailure> {
    let fail = |context: String| crate::harness::FuzzFailure::LpBudget(format!("facade {context}"));
    let modes = spec.facade_options();
    let sense = spec.lp.sense;
    let fresh = |work_units: u64| -> Result<Option<lp::LpSolution>, crate::harness::FuzzFailure> {
        let Some(mut fixture) = crate::harness::LpFixture::build(&spec.lp)? else {
            return Ok(None);
        };
        let opts = modes.capped(work_units).map_err(&fail)?;
        let sol = fixture
            .solver
            .solve_with(&opts)
            .map_err(|e| fail(format!("cap {work_units}: {e}")))?;
        check_facade_solution(&fixture, sense, modes, truth, &sol)
            .map_err(|e| fail(format!("cap {work_units}: {e}")))?;
        Ok(Some(sol))
    };
    let Some(mut resumed) = crate::harness::LpFixture::build(&spec.lp)? else {
        return Ok(());
    };

    for sub_ticks in spec.caps {
        let cap = clock::DetClock::sub_ticks_to_work_units(sub_ticks).max(1);
        let Some(sol) = fresh(cap)? else {
            return Ok(());
        };
        if sol.status() == lp::Status::Unsolved {
            seen.facade_stops += 1;
            if sol.safe_dual_bound().is_some() && matches!(truth, Truth::Optimal(_)) {
                seen.partial_bounds += 1;
            }
        } else if sol.work_units() < cap {
            let wider = fresh(cap * 2)?;
            if wider.as_ref() != Some(&sol) {
                return Err(fail(format!(
                    "settled as {sol:?} at cap {cap} but {wider:?} at twice it"
                )));
            }
            seen.replays += 1;
        }

        let opts = modes.capped(cap).map_err(&fail)?;
        let step = resumed
            .solver
            .solve_with(&opts)
            .map_err(|e| fail(format!("resumed cap {cap}: {e}")))?;
        check_facade_solution(&resumed, sense, modes, truth, &step)
            .map_err(|e| fail(format!("resumed cap {cap}: {e}")))?;
    }
    let last = resumed
        .solver
        .solve_with(&modes.options())
        .map_err(|e| fail(format!("resumed uncapped: {e}")))?;
    check_facade_solution(&resumed, sense, modes, truth, &last)
        .map_err(|e| fail(format!("resumed uncapped: {e}")))
}

/// Bridge view of the same LP: scaled and minimized.
struct Bridge<'a> {
    spec: &'a FuzzLpBudget,
    truth: &'a Truth,
    problem: problem::Problem,
    policy: policy::LpBridgePolicy,
}

impl Bridge<'_> {
    fn session(&self) -> Result<session::LpSession, session::SessionError> {
        session::LpSession::from_problem(&self.problem, self.policy)
    }

    /// A pivot limit stops between iterations, where a work cap may stop within one.
    fn pivots(&self) -> u32 {
        if self.spec.bridge_flags & 0x10 == 0 {
            10_000
        } else {
            1 + u32::from(self.spec.cutoff.unsigned_abs() & 7)
        }
    }

    fn request(&self, cap: u64) -> session::LpRequest {
        let mode = match self.spec.bridge_flags & 3 {
            0 | 1 => policy::BoundEvalMode::Direct,
            2 => policy::BoundEvalMode::Each,
            _ => policy::BoundEvalMode::Asked,
        };
        let cutoff = (self.spec.bridge_flags & 8 != 0).then_some(i64::from(self.spec.cutoff));
        session::LpRequest::from_policy(&self.policy)
            .with_bound_mode(mode)
            .with_cutoff(cutoff)
            .with_budget(
                policy::PositiveCount::const_new(self.pivots()),
                policy::DetBudget::from_sub_ticks(cap),
            )
    }

    /// Solves under `cap`, checks every claim, and returns the outcome with its recorded work.
    fn solve(
        &self,
        lp: &mut session::LpSession,
        cap: u64,
        seen: &mut Coverage,
    ) -> Result<(session::LpOutcome, u64), String> {
        let request = self.request(cap);
        let mut clk = new_clock();
        let outcome = lp
            .solve(request, None, &mut clk)
            .map_err(|e| e.to_string())?;
        let work = clk.spent_sub_ticks();
        self.check(&outcome, request.cutoff)?;
        self.check_steering(lp, &outcome)?;
        if outcome.is_budget_pause() {
            seen.bridge_stops += 1;
            let known = matches!(self.truth, Truth::Optimal(_));
            // A certification cut short must leave nothing behind that the next one trusts.
            for slice in [cap % 97, u64::MAX >> 20] {
                let mut frame = clk.push_frame_sub_ticks(slice);
                let late = lp
                    .certify_stopped_bound(None, frame.clock_mut())
                    .map_err(|e| e.to_string())?;
                let _ = frame.finish();
                self.check_safe(late)
                    .map_err(|e| format!("certified within {slice} after stopping: {e}"))?;
                seen.partial_bounds += u32::from(known && late.is_some());
            }
        }
        Ok((outcome, work))
    }

    /// Checks `steering_primal_iterate()` length/finiteness and no-displacement on `Optimal`.
    ///
    /// Default solo-simplex bridge policies do not activate the paused barrier interior branch on
    /// small 6x6 fuzz LPs, so this exercises length/finiteness and verifies an `Optimal` solve
    /// never returns a missing or displaced steering hint.
    fn check_steering(&self, lp: &session::LpSession, outcome: &session::LpOutcome) -> Check {
        let hint = lp.steering_primal_iterate();
        let expected_len = lp.lowered().col_map.len();
        if let Some(ref values) = hint {
            if values.len() != expected_len {
                return Err(format!(
                    "steering_primal_iterate len {} != col_map len {expected_len}",
                    values.len()
                ));
            }
            if !values.iter().all(|v| v.is_finite()) {
                return Err(format!(
                    "steering_primal_iterate contained non-finite value: {values:?}"
                ));
            }
        }
        if matches!(outcome, session::LpOutcome::Optimal { .. }) {
            let primal = lp.primal_iterate();
            if primal.is_some() && hint.is_none() {
                return Err(
                    "steering_primal_iterate returned None on Optimal with primal iterate"
                        .to_owned(),
                );
            }
            if hint != primal {
                return Err(format!(
                    "steering_primal_iterate {hint:?} != primal_iterate {primal:?} on Optimal"
                ));
            }
        }
        Ok(())
    }

    fn check(&self, outcome: &session::LpOutcome, cutoff: Option<i64>) -> Check {
        match *outcome {
            session::LpOutcome::Optimal {
                safe_bound,
                primal_dual_verified,
                ..
            } => {
                if primal_dual_verified && matches!(self.truth, Truth::Infeasible) {
                    return Err("verified an optimum of an infeasible LP".to_owned());
                }
                self.check_safe(safe_bound)
            }
            session::LpOutcome::Infeasible { verified, .. } => {
                if verified && matches!(self.truth, Truth::Optimal(_) | Truth::Unbounded) {
                    return Err(format!(
                        "verified infeasibility contradicts {:?}",
                        self.truth
                    ));
                }
                Ok(())
            }
            session::LpOutcome::Cutoff { safe_bound } => {
                if !cutoff.is_some_and(|limit| safe_bound.exceeds(limit)) {
                    return Err(format!("{safe_bound:?} does not exceed cutoff {cutoff:?}"));
                }
                self.check_safe(Some(safe_bound))
            }
            session::LpOutcome::Unsolved { bound, .. } => self.check_safe(bound),
        }
    }

    /// Bridge bounds are in scaled minimized units; the optimum is in the original ones.
    fn check_safe(&self, safe: Option<bound::Safe>) -> Check {
        let Some(safe) = safe else {
            return Ok(());
        };
        let raw = number::Rational::from_value(safe.value());
        let original = match self.problem.rescale() {
            Some(rescale) => rescale
                .unscale_objective(0, &raw)
                .map_err(|e| format!("failed to unscale {raw}: {e}"))?,
            None => raw,
        };
        check_bound(
            self.spec.lp.sense,
            self.truth,
            &original.into_big_rational(),
        )
    }

    /// Asks the engine itself for a shifted bound straight after an evaluation cut short, without
    /// the fresh evaluation the bridge puts in between.
    fn shift_after_cut_evaluation(
        &self,
        lp: &session::LpSession,
        cap: u64,
        seen: &mut Coverage,
    ) -> Check {
        let mut engine = simplex_session::Session::new(
            Arc::clone(&lp.lowered().simplex_model),
            self.policy.to_simplex_policy(),
        );
        let mut clk = new_clock();
        let budget = solve::Budget::new(solve::Pivots::new(self.pivots()))
            .with_work(clock::QuantizedCap::from_sub_ticks(cap));
        let request = solve::Request::new(budget).with_bound(solve::Bound::Direct);
        let outcome = engine
            .solve_with_clock(request, None, &mut clk)
            .map_err(|e| e.to_string())?;
        if !matches!(outcome, solve::Outcome::Unsolved(_)) || engine.iterate().is_none() {
            return Ok(());
        }
        let mut frame = clk.push_frame_sub_ticks(cap % 97);
        let cut = engine
            .bound_with_clock(frame.clock_mut())
            .map_err(|e| e.to_string())?;
        let _ = frame.finish();
        self.check_safe(cut)?;
        let shifted = engine
            .root_bound_with_clock(solve::Pivots::new(64), &mut clk)
            .map_err(|e| e.to_string())?;
        seen.shifts += u32::from(shifted.is_some());
        self.check_safe(shifted)
    }

    /// Solves a halved box and backs out again, leaving state that the next solve must not reuse.
    fn detour(&self, lp: &mut session::LpSession, cap: u64) -> Check {
        let col = column::Id::new(0);
        let Some(bounds) = lp.column_bounds(col) else {
            return Ok(());
        };
        let mid = bounds.lower().midpoint(bounds.upper());
        let mark = lp.mark();
        let _tightened = lp
            .tighten_column(col, domain::Side::Upper, mid)
            .map_err(|e| e.to_string())?;
        lp.solve(self.request(cap), None, &mut new_clock())
            .map_err(|e| e.to_string())?;
        lp.undo(mark).map_err(|e| e.to_string())
    }
}

fn new_clock() -> clock::DetClock {
    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default())
}

/// Lowers the LP with its open sides kept open, which the bridge steers over but never owns.
fn bridge_problem(lp: &crate::harness::FuzzLp) -> Option<problem::Problem> {
    let mut builder = builder::Builder::new();
    let mut cols = Vec::with_capacity(lp.bounds.len());
    for &bound in &lp.bounds {
        let bounds = match bound {
            crate::harness::FuzzLpBound::Bounded { lower, upper } => {
                scalar::Bounds::between(lower, upper).ok()?
            }
            crate::harness::FuzzLpBound::AtLeast(lower) => scalar::Bounds::at_least(lower),
            crate::harness::FuzzLpBound::AtMost(upper) => scalar::Bounds::at_most(upper),
            crate::harness::FuzzLpBound::Free => scalar::Bounds::free(),
        };
        cols.push(
            builder
                .add_var(bounds, column::Integrality::Continuous)
                .ok()?,
        );
    }
    let mut origins = 0_u32..;
    for row in lp.rows.iter().filter(|row| !row.terms.is_empty()) {
        let terms = row
            .terms
            .iter()
            .filter_map(|&(col, coeff)| Some((*cols.get(col)?, coeff)))
            .collect();
        let origin = constraint::Origin::Model(constraint::Tag::new(origins.next()?));
        builder.add_linear_domain(terms, row.range, origin).ok()?;
    }
    let sense = match lp.sense {
        crate::harness::FuzzSense::Minimize => objective::Sense::Minimize,
        crate::harness::FuzzSense::Maximize => objective::Sense::Maximize,
    };
    let costs = cols.iter().copied().zip(lp.costs.iter().copied());
    builder
        .add_level(
            sense,
            costs.filter(|&(_, cost)| cost != 0),
            0_i64,
            objective::HoldRule::exact(),
        )
        .ok()?;
    builder.build().ok()
}

fn check_bridge(spec: &FuzzLpBudget, truth: &Truth, seen: &mut Coverage) -> Check {
    let Some(problem) = bridge_problem(&spec.lp) else {
        return Ok(());
    };
    let mut lp_policy = policy::LpBridgePolicy::default();
    lp_policy.method = match spec.flags & 3 {
        0 => policy::SimplexMethodMode::Dual,
        1 => policy::SimplexMethodMode::Primal,
        2 => policy::SimplexMethodMode::Sifting,
        _ => policy::SimplexMethodMode::Auto,
    };
    if spec.flags & 0x10 != 0 {
        lp_policy.scaling = policy::ScalingMode::BoxRow;
    }
    let bridge = Bridge {
        spec,
        truth,
        problem,
        policy: lp_policy,
    };
    let Ok(mut resumed) = bridge.session() else {
        return Ok(());
    };

    for cap in spec.caps {
        let mut fresh = bridge.session().map_err(|e| e.to_string())?;
        let (outcome, work) = bridge
            .solve(&mut fresh, cap, seen)
            .map_err(|e| format!("bridge cap {cap}: {e}"))?;
        if !outcome.is_budget_pause() && work < cap {
            let mut again = bridge.session().map_err(|e| e.to_string())?;
            let wider = bridge
                .solve(&mut again, cap * 2, seen)
                .map_err(|e| format!("bridge cap {}: {e}", cap * 2))?;
            // Bounds carry the identity of their session, which the debug form leaves out.
            let (narrow, wide) = (format!("{:?}", (&outcome, work)), format!("{wider:?}"));
            if narrow != wide {
                return Err(format!(
                    "bridge settled as {narrow} at cap {cap} but {wide} at twice it"
                ));
            }
            seen.replays += 1;
        }

        bridge
            .shift_after_cut_evaluation(&fresh, cap, seen)
            .map_err(|e| format!("engine cap {cap}: {e}"))?;
        if spec.bridge_flags & 4 != 0 {
            bridge
                .detour(&mut resumed, cap)
                .map_err(|e| format!("bridge detour at cap {cap}: {e}"))?;
        }
        bridge
            .solve(&mut resumed, cap, seen)
            .map_err(|e| format!("resumed bridge cap {cap}: {e}"))?;
    }
    bridge
        .solve(&mut resumed, 1 << 40, seen)
        .map(|_| ())
        .map_err(|e| format!("resumed bridge uncapped: {e}"))
}

#[cfg(test)]
mod tests {
    use milp_core::domain;

    use crate::SplitMix64;

    #[test]
    fn random_lps_stay_exact_at_every_cap_and_reach_every_path() {
        let mut rng = SplitMix64::new(0x1B0D_6E7F_0A57_0001);
        let mut seen = super::Coverage::default();
        for case in 0..2_000 {
            let mut bytes = vec![0_u8; rng.range_usize(16, 640)];
            rng.fill_bytes(&mut bytes);
            let Some(spec) = super::FuzzLpBudget::decode(&bytes) else {
                continue;
            };
            assert_eq!(
                super::run(&spec, &mut seen),
                Ok(()),
                "case {case}: {spec:?}"
            );
        }
        assert!(
            seen.facade_stops > 100
                && seen.bridge_stops > 100
                && seen.partial_bounds > 100
                && seen.shifts > 100
                && seen.replays > 100,
            "{seen:?}"
        );
    }

    #[test]
    fn degenerate_inputs_are_accepted() {
        for data in [&[][..], &[0], &[255; 15], &[255; 700]] {
            assert_eq!(super::check_lp_partial_budget(data), Ok(()));
        }
    }

    #[test]
    fn bounds_are_compared_in_the_direction_of_the_objective() {
        use crate::harness::FuzzSense::{Maximize, Minimize};
        let big = |v: i64| super::BigRational::from_integer(v.into());
        let truth = super::Truth::Optimal(big(5));
        assert!(super::check_bound(Minimize, &truth, &big(5)).is_ok());
        assert!(super::check_bound(Minimize, &truth, &big(6)).is_err());
        assert!(super::check_bound(Maximize, &truth, &big(6)).is_ok());
        assert!(super::check_bound(Maximize, &truth, &big(4)).is_err());
        assert!(super::check_bound(Minimize, &super::Truth::Unbounded, &big(0)).is_err());
    }

    #[test]
    fn rescaled_maximize_bounds_are_checked_in_original_units() {
        // Common factors in the row and the costs make the problem rescale both.
        let lp = crate::harness::FuzzLp {
            sense: crate::harness::FuzzSense::Maximize,
            bounds: vec![crate::harness::FuzzLpBound::Bounded { lower: 0, upper: 9 }; 2],
            rows: vec![crate::harness::canonical_row(
                [(0, 14), (1, 21)],
                domain::Range::AtMost(70),
            )],
            costs: vec![6, 10],
        };
        for flags in 0..32 {
            for caps in [[0, 1, 200, 600], [1_000, 2_000, 4_000, 60_000]] {
                let spec = super::FuzzLpBudget {
                    lp: lp.clone(),
                    caps,
                    flags,
                    bridge_flags: flags,
                    cutoff: -40,
                };
                assert_eq!(super::verify_lp_budget_spec(&spec), Ok(()), "{spec:?}");
            }
        }
    }

    #[test]
    fn stopped_free_column_bounds_survive_an_interrupted_certification() {
        // The optimum is -48/7; a shift over reduced costs left unfinished once certified 2/3.
        let lp = crate::harness::FuzzLp {
            sense: crate::harness::FuzzSense::Minimize,
            bounds: vec![
                crate::harness::FuzzLpBound::Free,
                crate::harness::FuzzLpBound::AtLeast(0),
            ],
            rows: vec![
                crate::harness::canonical_row(
                    [(0, 6), (1, 2)],
                    domain::Range::between(1, 53).unwrap(),
                ),
                crate::harness::canonical_row(
                    [(0, 2), (1, 3)],
                    domain::Range::between(2, 53).unwrap(),
                ),
            ],
            costs: vec![4, 1],
        };
        let mut seen = super::Coverage::default();
        for case in 0..256_u64 {
            let spec = super::FuzzLpBudget {
                lp: lp.clone(),
                caps: std::array::from_fn(|k| 97 * (case + 256 * k as u64)),
                flags: case as u8,
                bridge_flags: 0x10,
                cutoff: (case >> 3) as i8,
            };
            assert_eq!(super::run(&spec, &mut seen), Ok(()), "{spec:?}");
        }
        assert!(seen.partial_bounds > 100 && seen.shifts > 100, "{seen:?}");
    }
}
