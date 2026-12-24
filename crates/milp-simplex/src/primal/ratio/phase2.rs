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

pub(super) fn choose_phase2_inner(
    basis: &basis::Basis,
    (model, recovery): (Option<&model::Model>, Option<&recovery::Recovery>),
    state: &state::State,
    entering: super::EnteringInfo,
    params: super::RatioParams,
) -> Result<(super::StepOutcome, u64), session::InvariantError> {
    let missing_basic = session::InvariantError {
        at: &"partition::basic_at",
    };
    let missing_primal = session::InvariantError {
        at: &"primal::value",
    };
    let missing_domain = session::InvariantError { at: &"domain::get" };

    let column = basis.workspace().column();
    let col_keys = column.keys_slice();
    let col_vals = column.values();
    let partition = state.partition();
    let basics = partition.basic_slice();
    let primals = state.primal().values();
    let scaled: &[domain::Scaled] = state.domain().scaled_slice();
    let boxes = state.domain().boxes_slice();
    let freshness = super::FactorFreshness::from_basis(basis);
    let (low_e, up_e) = state.domain().get(entering.var)?;
    let opp_side = super::opposite_side(entering.side)?;
    let opp_bound_finite = match opp_side {
        partition::Status::Lower | partition::Status::Basic(_) => low_e.is_finite(),
        partition::Status::Upper => up_e.is_finite(),
    };
    let opp_role = match model {
        Some(m) => phase::effective_steering(m, state.domain(), entering.var)
            .side(super::bound_side(opp_side)),
        None if opp_bound_finite => column::SideRole::Owned,
        None => column::SideRole::Steering,
    };
    let x_e = state.primal().value(entering.var)?;
    let span = if !opp_bound_finite {
        f64::INFINITY
    } else if state.domain().is_free_interior(entering.var, x_e) {
        match opp_side {
            partition::Status::Lower | partition::Status::Basic(_) => (x_e - low_e).max(0.0),
            partition::Status::Upper => (up_e - x_e).max(0.0),
        }
    } else {
        (up_e - low_e).max(0.0)
    };

    let is_bland = params.polish == super::PolishMode::BlandStrict;
    let delta = if is_bland { 0.0 } else { params.expand_delta };
    let sign_neg = -entering.sign.factor();
    let tiny_floor = if model.is_some() {
        super::TINY_OWNED_PIVOT
    } else {
        params.pivot_tol
    };

    let mut max_alpha = 0.0_f64;
    for &pos in col_keys {
        max_alpha = max_alpha.max(col_vals.get(pos.slot()).copied().unwrap_or(0.0).abs());
    }
    let noise_floor = params.pivot_tol.max(1e-12 * max_alpha);
    let pivot_floor = params.pivot_tol.max(params.pivot_rel * max_alpha);
    let min_safe_alpha = policy::LU_PIVOT_ABSOLUTE.max(1e-10 * max_alpha);

    let init_owned_relaxed = if opp_role == column::SideRole::Owned && span.is_finite() {
        span + delta
    } else {
        f64::INFINITY
    };
    let init_owned_exact = if opp_role == column::SideRole::Owned {
        span
    } else {
        f64::INFINITY
    };
    let init_steered_relaxed = if span.is_finite() {
        span + delta
    } else {
        f64::INFINITY
    };
    let mut owned = ClassState::new(init_owned_relaxed, init_owned_exact);
    let mut steered = ClassState::new(init_steered_relaxed, span);
    let pass1_covers_pass2 = pivot_floor >= noise_floor && pivot_floor >= tiny_floor;
    owned.track.overflow = !pass1_covers_pass2;
    steered.track.overflow = !pass1_covers_pass2;
    let mut any_tiny_owned_blocker = false;
    let mut tiny_owned_best: Option<super::Leaving> = None;
    let mut scan_ops = 0_u64;

    // Pass 1: partition owned vs steering blockers cleanly across `[noise_floor, inf)` and guard
    // tiny owned pivots against accidentally escaping onto `±2^53` steering stand-ins.
    for &position in col_keys {
        scan_ops = scan_ops.saturating_add(1);
        let pos_slot = position.slot();
        let alpha = col_vals.get(pos_slot).copied().unwrap_or(0.0);
        let alpha_abs = alpha.abs();
        if alpha_abs < tiny_floor {
            continue;
        }
        let basic = *basics.get(pos_slot).ok_or(missing_basic)?;
        let basic_slot = basic.slot();
        let x_b = *primals.get(basic_slot).ok_or(missing_primal)?;
        let bounds = *scaled.get(basic_slot).ok_or(missing_domain)?;
        let (low_b, up_b) = (bounds.lower, bounds.upper);
        let steering = steering_fast(model, boxes, basic, basic_slot);

        let dir = sign_neg * alpha;
        let (slack, out_side, is_owned) = if dir < 0.0 {
            if !low_b.is_finite() {
                continue;
            }
            let own = steering.is_none_or(|s| !s.lower.is_steering());
            if !own && x_b <= low_b {
                continue;
            }
            (x_b - low_b, partition::Status::Lower, own)
        } else if up_b.is_finite() {
            let own = steering.is_none_or(|s| !s.upper.is_steering());
            if !own && x_b >= up_b {
                continue;
            }
            (up_b - x_b, partition::Status::Upper, own)
        } else {
            continue;
        };

        // `sign_neg` is always ±1.0, so `dir.abs() == alpha_abs` bit-identically.
        let exact = slack.max(0.0) / alpha_abs;
        let relaxed = (slack + delta).max(0.0) / alpha_abs;
        let make = || super::Leaving {
            position,
            var: basic,
            side: out_side,
            alpha,
            step: exact,
            class: super::StepClass::of(exact),
        };
        if alpha_abs < noise_floor {
            if is_owned {
                any_tiny_owned_blocker = true;
                if !super::is_tabu(recovery, position, entering.var)
                    && tiny_owned_best.is_none_or(|prev| exact < prev.step)
                {
                    tiny_owned_best = Some(make());
                }
            }
            continue;
        }
        let tabu = super::is_tabu(recovery, position, entering.var);
        let class = if is_owned { &mut owned } else { &mut steered };
        class.record(
            (is_bland, is_owned, tabu),
            (exact, relaxed, alpha_abs, pivot_floor),
            make,
        );
    }

    if !owned.any_blocker && any_tiny_owned_blocker {
        if model.is_some()
            && opp_role == column::SideRole::Owned
            && span.is_finite()
            && let Some(tiny) = tiny_owned_best
            && span <= tiny.step
        {
            return Ok((
                super::StepOutcome::FlipEntering {
                    step: span,
                    class: super::StepClass::of(span),
                },
                scan_ops,
            ));
        }
        if freshness == super::FactorFreshness::Stale {
            return Ok((super::StepOutcome::RefactorNeeded, scan_ops));
        }
        if let Some(tiny) = tiny_owned_best
            && tiny.alpha.abs() >= min_safe_alpha
        {
            return Ok((super::StepOutcome::Pivot(tiny), scan_ops));
        }
        return Ok((super::StepOutcome::TabuBlocked, scan_ops));
    }

    let use_owned_only = owned.any_blocker || any_tiny_owned_blocker;
    let active = if use_owned_only { &owned } else { &steered };
    let min_exact = active.min_exact;
    let step_cap = if is_bland {
        active.min_exact
    } else {
        active.min_relaxed
    };
    if !step_cap.is_finite() {
        return Ok((super::StepOutcome::SteeredUnbounded, scan_ops));
    }

    if model.is_some() && opp_role == column::SideRole::Owned && span <= min_exact {
        return Ok((
            super::StepOutcome::FlipEntering {
                step: span,
                class: super::StepClass::of(span),
            },
            scan_ops,
        ));
    }

    // Pass 2: select candidate inside `step_cap` with largest `|alpha|` (or smallest var for Bland).
    let (chosen, saw_tabu_blocker) = if !active.track.overflow && !active.any_pivot_floor {
        scan_ops = scan_ops.saturating_add(u64::try_from(col_keys.len()).unwrap_or(u64::MAX));
        (None, false)
    } else if !active.track.overflow {
        scan_ops = scan_ops.saturating_add(u64::try_from(col_keys.len()).unwrap_or(u64::MAX));
        active.track.resolve(step_cap, is_bland)
    } else {
        let mut chosen: Option<super::Leaving> = None;
        let mut best_alpha_abs = -1.0_f64;
        let mut saw_tabu_blocker = false;
        for &position in col_keys {
            scan_ops = scan_ops.saturating_add(1);
            let pos_slot = position.slot();
            let alpha = col_vals.get(pos_slot).copied().unwrap_or(0.0);
            let alpha_abs = alpha.abs();
            if alpha_abs < pivot_floor {
                continue;
            }
            let basic = *basics.get(pos_slot).ok_or(missing_basic)?;
            let basic_slot = basic.slot();
            let x_b = *primals.get(basic_slot).ok_or(missing_primal)?;
            let bounds = *scaled.get(basic_slot).ok_or(missing_domain)?;
            let (low_b, up_b) = (bounds.lower, bounds.upper);
            let steering = steering_fast(model, boxes, basic, basic_slot);
            let dir = sign_neg * alpha;
            let (slack, out_side, is_owned) = if dir < 0.0 {
                if !low_b.is_finite() {
                    continue;
                }
                let own = steering.is_none_or(|s| !s.lower.is_steering());
                if !own && x_b <= low_b {
                    continue;
                }
                ((x_b - low_b).max(0.0), partition::Status::Lower, own)
            } else if up_b.is_finite() {
                let own = steering.is_none_or(|s| !s.upper.is_steering());
                if !own && x_b >= up_b {
                    continue;
                }
                ((up_b - x_b).max(0.0), partition::Status::Upper, own)
            } else {
                continue;
            };
            if use_owned_only && !is_owned {
                continue;
            }
            let ratio = slack / alpha_abs;
            if ratio > step_cap {
                continue;
            }
            if super::is_tabu(recovery, position, entering.var) {
                saw_tabu_blocker = true;
                continue;
            }
            let replace = match chosen {
                None => true,
                Some(prev) => {
                    if is_bland {
                        basic < prev.var
                    } else {
                        alpha_abs
                            .total_cmp(&best_alpha_abs)
                            .then_with(|| prev.var.cmp(&basic))
                            .is_gt()
                    }
                }
            };
            if replace {
                best_alpha_abs = alpha_abs;
                chosen = Some(super::Leaving {
                    position,
                    var: basic,
                    side: out_side,
                    alpha,
                    step: ratio,
                    class: super::StepClass::of(ratio),
                });
            }
        }
        (chosen, saw_tabu_blocker)
    };

    if chosen.is_none()
        && let Some(fallback) = active.subfloor_best
        && fallback.step <= step_cap
    {
        if freshness == super::FactorFreshness::Stale {
            return Ok((super::StepOutcome::RefactorNeeded, scan_ops));
        }
        if fallback.alpha.abs() >= min_safe_alpha {
            return Ok((super::StepOutcome::Pivot(fallback), scan_ops));
        }
        return Ok((super::StepOutcome::TabuBlocked, scan_ops));
    }

    if chosen.is_none() && (saw_tabu_blocker || (owned.saw_tabu_subfloor && step_cap.is_finite())) {
        return Ok((super::StepOutcome::TabuBlocked, scan_ops));
    }

    if opp_role == column::SideRole::Owned
        && span.is_finite()
        && (span <= min_exact || chosen.is_none())
    {
        return Ok((
            super::StepOutcome::FlipEntering {
                step: span,
                class: super::StepClass::of(span),
            },
            scan_ops,
        ));
    }

    if opp_role == column::SideRole::Steering
        && !owned.any_blocker
        && !any_tiny_owned_blocker
        && span.is_finite()
        && span <= min_exact
    {
        return Ok((
            super::StepOutcome::FlipEntering {
                step: span,
                class: super::StepClass::of(span),
            },
            scan_ops,
        ));
    }

    match chosen {
        Some(leaving) => Ok((super::StepOutcome::Pivot(leaving), scan_ops)),
        None if opp_role == column::SideRole::Steering
            && span.is_finite()
            && !any_tiny_owned_blocker =>
        {
            Ok((
                super::StepOutcome::FlipEntering {
                    step: span,
                    class: super::StepClass::of(span),
                },
                scan_ops,
            ))
        }
        None => Ok((super::StepOutcome::SteeredUnbounded, scan_ops)),
    }
}
