//! Phase II Harris two-pass EXPAND and strict Bland ratio-test selection.

mod track;

use milp_core::index::Key as _;

use crate::basis::{self, recovery};
use crate::model::{self, column};
use crate::primal::phase;
use crate::state::{self, domain, partition};
use crate::{policy, session, slot};

struct ClassState {
    min_relaxed: f64,
    min_exact: f64,
    any_blocker: bool,
    any_pivot_floor: bool,
    subfloor_best: Option<super::Leaving>,
    saw_tabu_subfloor: bool,
    track: track::Pass1Track,
}

impl ClassState {
    fn new(min_relaxed: f64, min_exact: f64) -> ClassState {
        ClassState {
            min_relaxed,
            min_exact,
            any_blocker: false,
            any_pivot_floor: false,
            subfloor_best: None,
            saw_tabu_subfloor: false,
            track: track::Pass1Track::new(),
        }
    }

    #[inline]
    fn record(
        &mut self,
        (is_bland, count_tabu_subfloor, tabu): (bool, bool, bool),
        (exact, relaxed, alpha_abs, pivot_floor): (f64, f64, f64, f64),
        make: impl FnOnce() -> super::Leaving,
    ) {
        self.any_blocker = true;
        if exact < self.min_exact {
            self.min_exact = exact;
        }
        if relaxed < self.min_relaxed {
            self.min_relaxed = relaxed;
            if !is_bland && !self.track.overflow {
                self.track.prune(self.min_relaxed);
            }
        }
        if alpha_abs < pivot_floor {
            if tabu {
                if count_tabu_subfloor {
                    self.saw_tabu_subfloor = true;
                }
            } else {
                let replace = self.subfloor_best.is_none_or(|prev| {
                    exact
                        .total_cmp(&prev.step)
                        .then_with(|| prev.alpha.abs().total_cmp(&alpha_abs))
                        .is_lt()
                });
                if replace {
                    self.subfloor_best = Some(make());
                }
            }
        } else {
            self.any_pivot_floor = true;
            if is_bland {
                self.track.record_bland(exact, tabu, make);
            } else if exact.is_nan() || relaxed.is_nan() {
                self.track.overflow = true;
            } else if exact <= self.min_relaxed {
                if tabu {
                    self.track.note_tabu(exact);
                } else {
                    self.track.record_standard(exact, self.min_relaxed, make());
                }
            }
        }
    }
}

#[inline]
fn steering_fast(
    model: Option<&model::Model>,
    boxes: &[column::Bounds],
    basic: slot::Var,
    basic_slot: usize,
) -> Option<column::Steering> {
    model.map(|m| match (m.bounds(basic), boxes.get(basic_slot)) {
        (Some(built), Some(&now)) => m.steering_of(basic).in_force(built, now),
        _ => m.steering_of(basic),
    })
}

// The basics along the entering column and the bounds they move towards.
#[derive(Clone, Copy)]
struct Blockers<'a> {
    model: Option<&'a model::Model>,
    keys: &'a [slot::Position],
    alphas: &'a [f64],
    basics: &'a [slot::Var],
    primals: &'a [f64],
    scaled: &'a [domain::Scaled],
    boxes: &'a [column::Bounds],
    sign_neg: f64,
}

impl Blockers<'_> {
    #[inline]
    fn alpha(&self, position: slot::Position) -> f64 {
        self.alphas.get(position.slot()).copied().unwrap_or(0.0)
    }

    // The basic at `position` and the bound it reaches at the rate `dir`. `None` without a finite
    // one, or past a steering stand-in.
    #[inline(always)]
    fn ahead(
        &self,
        position: slot::Position,
        dir: f64,
    ) -> Result<Option<Ahead>, session::InvariantError> {
        let var = *self
            .basics
            .get(position.slot())
            .ok_or(session::InvariantError {
                at: &"partition::basic_at",
            })?;
        let slot = var.slot();
        let x = *self.primals.get(slot).ok_or(session::InvariantError {
            at: &"primal::value",
        })?;
        let bounds = *self
            .scaled
            .get(slot)
            .ok_or(session::InvariantError { at: &"domain::get" })?;
        let (low, up) = (bounds.lower, bounds.upper);
        let steering = steering_fast(self.model, self.boxes, var, slot);
        let (slack, side, is_owned) = if dir < 0.0 {
            if !low.is_finite() {
                return Ok(None);
            }
            let is_owned = steering.is_none_or(|s| !s.lower.is_steering());
            if !is_owned && x <= low {
                return Ok(None);
            }
            (x - low, partition::Status::Lower, is_owned)
        } else if up.is_finite() {
            let is_owned = steering.is_none_or(|s| !s.upper.is_steering());
            if !is_owned && x >= up {
                return Ok(None);
            }
            (up - x, partition::Status::Upper, is_owned)
        } else {
            return Ok(None);
        };
        Ok(Some(Ahead {
            var,
            side,
            slack,
            is_owned,
        }))
    }
}

// The bound a basic moves towards: its distance, and whether the model owns it.
#[derive(Clone, Copy)]
struct Ahead {
    var: slot::Var,
    side: partition::Status,
    slack: f64,
    is_owned: bool,
}

// How far the entering variable's opposite bound is, and whether the model owns it.
#[derive(Clone, Copy)]
struct Opposite {
    role: column::SideRole,
    span: f64,
}

impl Opposite {
    fn of(
        model: Option<&model::Model>,
        state: &state::State,
        entering: super::EnteringInfo,
    ) -> Result<Opposite, session::InvariantError> {
        let (low, up) = state.domain().get(entering.var)?;
        let side = super::opposite_side(entering.side)?;
        let is_finite = match side {
            partition::Status::Lower | partition::Status::Basic(_) => low.is_finite(),
            partition::Status::Upper => up.is_finite(),
        };
        let role = match model {
            Some(m) => phase::effective_steering(m, state.domain(), entering.var)
                .side(super::bound_side(side)),
            None if is_finite => column::SideRole::Owned,
            None => column::SideRole::Steering,
        };
        let x = state.primal().value(entering.var)?;
        let span = if !is_finite {
            f64::INFINITY
        } else if state.domain().is_free_interior(entering.var, x) {
            match side {
                partition::Status::Lower | partition::Status::Basic(_) => (x - low).max(0.0),
                partition::Status::Upper => (up - x).max(0.0),
            }
        } else {
            (up - low).max(0.0)
        };
        Ok(Opposite { role, span })
    }

    fn is_owned(self) -> bool {
        self.role == column::SideRole::Owned
    }
}

// The tolerances and guards of one ratio test. The passes take it and the blockers by value, which
// keeps their fields in registers.
#[derive(Clone, Copy)]
struct Harris<'a> {
    recovery: Option<&'a recovery::Recovery>,
    entering: slot::Var,
    freshness: super::FactorFreshness,
    is_bland: bool,
    delta: f64,
    // Entries below `tiny` are no blockers, those below `noise` block without a ratio of their
    // own, and those below `pivot` are pivoted on only when nothing else blocks, never below
    // `safe`.
    tiny: f64,
    noise: f64,
    pivot: f64,
    safe: f64,
}

// The entries too small for a ratio of their own that sit before owned bounds.
struct Tiny {
    any: bool,
    best: Option<super::Leaving>,
}

impl Harris<'_> {
    #[inline]
    fn is_tabu(self, position: slot::Position) -> bool {
        super::is_tabu(self.recovery, position, self.entering)
    }

    // Partitions owned from steering blockers cleanly across `[noise, inf)`, and guards tiny owned
    // pivots against accidentally escaping onto `±2^53` steering stand-ins.
    #[inline]
    fn first_pass(
        self,
        blockers: Blockers<'_>,
        owned: &mut ClassState,
        steered: &mut ClassState,
    ) -> Result<Tiny, session::InvariantError> {
        let mut tiny = Tiny {
            any: false,
            best: None,
        };
        for &position in blockers.keys {
            let alpha = blockers.alpha(position);
            let alpha_abs = alpha.abs();
            if alpha_abs < self.tiny {
                continue;
            }
            let dir = blockers.sign_neg * alpha;
            let Some(Ahead {
                var: basic,
                side,
                slack,
                is_owned,
            }) = blockers.ahead(position, dir)?
            else {
                continue;
            };

            // `sign_neg` is always ±1.0, so `dir.abs() == alpha_abs` bit-identically.
            let exact = slack.max(0.0) / alpha_abs;
            let relaxed = (slack + self.delta).max(0.0) / alpha_abs;
            let make = || super::Leaving {
                position,
                var: basic,
                side,
                alpha,
                step: exact,
                class: super::StepClass::of(exact),
            };
            if alpha_abs < self.noise {
                if is_owned {
                    tiny.any = true;
                    if !self.is_tabu(position) && tiny.best.is_none_or(|prev| exact < prev.step) {
                        tiny.best = Some(make());
                    }
                }
                continue;
            }
            let tabu = self.is_tabu(position);
            let class = if is_owned { &mut *owned } else { &mut *steered };
            class.record(
                (self.is_bland, is_owned, tabu),
                (exact, relaxed, alpha_abs, self.pivot),
                make,
            );
        }
        Ok(tiny)
    }

    // Selects the candidate inside `step_cap` with the largest `|alpha|` (or the smallest variable
    // for Bland), and whether a tabu one was passed over.
    fn second_pass(
        self,
        blockers: Blockers<'_>,
        owned_only: bool,
        step_cap: f64,
    ) -> Result<(Option<super::Leaving>, bool), session::InvariantError> {
        let mut chosen: Option<super::Leaving> = None;
        let mut saw_tabu = false;
        for &position in blockers.keys {
            let alpha = blockers.alpha(position);
            let alpha_abs = alpha.abs();
            if alpha_abs < self.pivot {
                continue;
            }
            let dir = blockers.sign_neg * alpha;
            let Some(Ahead {
                var: basic,
                side,
                slack,
                is_owned,
            }) = blockers.ahead(position, dir)?
            else {
                continue;
            };
            let ratio = slack.max(0.0) / alpha_abs;
            if (owned_only && !is_owned) || ratio > step_cap {
                continue;
            }
            if self.is_tabu(position) {
                saw_tabu = true;
                continue;
            }
            let replaces = chosen.is_none_or(|prev| {
                if self.is_bland {
                    basic < prev.var
                } else {
                    alpha_abs
                        .total_cmp(&prev.alpha.abs())
                        .then_with(|| prev.var.cmp(&basic))
                        .is_gt()
                }
            });
            if replaces {
                chosen = Some(super::Leaving {
                    position,
                    var: basic,
                    side,
                    alpha,
                    step: ratio,
                    class: super::StepClass::of(ratio),
                });
            }
        }
        Ok((chosen, saw_tabu))
    }

    // Settles for an entry below the pivot floor, once a fresh factor has confirmed it.
    fn weak_pivot(self, leaving: Option<super::Leaving>) -> super::StepOutcome {
        if self.freshness == super::FactorFreshness::Stale {
            return super::StepOutcome::RefactorNeeded;
        }
        leaving
            .filter(|weak| weak.alpha.abs() >= self.safe)
            .map_or(super::StepOutcome::TabuBlocked, super::StepOutcome::Pivot)
    }
}

pub(super) fn choose_phase2_inner(
    basis: &basis::Basis,
    (model, recovery, weak): (
        Option<&model::Model>,
        Option<&recovery::Recovery>,
        super::WeakEntries,
    ),
    state: &state::State,
    entering: super::EnteringInfo,
    params: super::RatioParams,
) -> Result<(super::StepOutcome, u64), session::InvariantError> {
    let column = basis.workspace().column();
    let blockers = Blockers {
        model,
        keys: column.keys_slice(),
        alphas: column.values(),
        basics: state.partition().basic_slice(),
        primals: state.primal().values(),
        scaled: state.domain().scaled_slice(),
        boxes: state.domain().boxes_slice(),
        sign_neg: -entering.sign.factor(),
    };
    let max_alpha = blockers
        .keys
        .iter()
        .fold(0.0_f64, |max, &pos| max.max(blockers.alpha(pos).abs()));
    let is_bland = params.polish == super::PolishMode::BlandStrict;
    let safe = policy::LU_PIVOT_ABSOLUTE.max(1e-10 * max_alpha);
    let noise = params.pivot_tol.max(1e-12 * max_alpha);
    let harris = Harris {
        recovery,
        entering: entering.var,
        freshness: super::FactorFreshness::from_basis(basis),
        is_bland,
        delta: if is_bland { 0.0 } else { params.expand_delta },
        tiny: if model.is_some() {
            super::TINY_OWNED_PIVOT
        } else {
            params.pivot_tol
        },
        noise: match weak {
            super::WeakEntries::Block => noise,
            super::WeakEntries::Pass => noise.max(safe),
        },
        pivot: params.pivot_tol.max(params.pivot_rel * max_alpha),
        safe,
    };
    let opposite = Opposite::of(model, state, entering)?;
    let Opposite { span, .. } = opposite;
    let flip = super::StepOutcome::flip(span);
    let may_flip = model.is_some() && opposite.is_owned();

    let relaxed = if span.is_finite() {
        span + harris.delta
    } else {
        f64::INFINITY
    };
    let mut owned = if opposite.is_owned() {
        ClassState::new(relaxed, span)
    } else {
        ClassState::new(f64::INFINITY, f64::INFINITY)
    };
    let mut steered = ClassState::new(relaxed, span);
    let covers_second = harris.pivot >= harris.noise && harris.pivot >= harris.tiny;
    owned.track.overflow = !covers_second;
    steered.track.overflow = !covers_second;
    let tiny = harris.first_pass(blockers, &mut owned, &mut steered)?;
    let scan_ops = u64::try_from(blockers.keys.len()).unwrap_or(u64::MAX);
    if !owned.any_blocker && tiny.any {
        let flips = may_flip && span.is_finite() && tiny.best.is_some_and(|tiny| span <= tiny.step);
        let outcome = if flips {
            flip
        } else {
            harris.weak_pivot(tiny.best)
        };
        return Ok((outcome, scan_ops));
    }

    // Tiny owned entries without any other owned blocker have returned above.
    let owned_only = owned.any_blocker;
    let active = if owned_only { &owned } else { &steered };
    let step_cap = if is_bland {
        active.min_exact
    } else {
        active.min_relaxed
    };
    if !step_cap.is_finite() {
        return Ok((super::StepOutcome::SteeredUnbounded, scan_ops));
    }
    if may_flip && span <= active.min_exact {
        return Ok((flip, scan_ops));
    }

    // The first pass kept what the second would find unless it overflowed; either is charged.
    let (chosen, saw_tabu) = if active.track.overflow {
        harris.second_pass(blockers, owned_only, step_cap)?
    } else if active.any_pivot_floor {
        active.track.resolve(step_cap, is_bland)
    } else {
        (None, false)
    };
    let weak = active.subfloor_best.filter(|weak| weak.step <= step_cap);
    let flips = span.is_finite()
        && if opposite.is_owned() {
            span <= active.min_exact || chosen.is_none()
        } else {
            !tiny.any && (chosen.is_none() || (!owned_only && span <= active.min_exact))
        };
    let outcome = match chosen {
        None if weak.is_some() => harris.weak_pivot(weak),
        None if saw_tabu || owned.saw_tabu_subfloor => super::StepOutcome::TabuBlocked,
        _ if flips => flip,
        Some(leaving) => super::StepOutcome::Pivot(leaving),
        None => super::StepOutcome::SteeredUnbounded,
    };
    Ok((outcome, scan_ops.saturating_add(scan_ops)))
}
