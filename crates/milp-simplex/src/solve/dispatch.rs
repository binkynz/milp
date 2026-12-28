//! Algorithm dispatch and fallback ladders for [`crate::solve()`] and [`crate::Session`].

use milp_core::units::{FiniteF64, finite_f64};

use crate::basis::SimplexCore;
use crate::model::Model;
use crate::policy::{Method, SimplexPolicy};

/// Caller context informing [`Dispatcher::choose`] whether warm-start reuse is active.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SolveContext {
    /// Fresh single-shot LP solve.
    Fresh,
    /// Incremental warm-start session solve.
    Session,
}

/// One step in a primary-plus-fallback execution sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Attempt {
    pub(super) method: Method,
    pub(super) should_tighten_tols: bool,
}

/// Tightened tolerance target used on the final dual simplex retry.
const TIGHT_TOL: FiniteF64 = finite_f64!(1e-9);

/// Shape- and warmth-based LP algorithm selector.
pub(super) struct Dispatcher;

impl Dispatcher {
    /// Selects the primary LP method for `model` and `core`.
    pub(super) fn choose(model: &Model, core: &SimplexCore, context: SolveContext) -> Method {
        match core.policy().method() {
            Method::Auto => {
                if context == SolveContext::Session && core.factor().is_some() {
                    return Method::Dual;
                }
                let m = model.row_count();
                let n = model.var_count();
                if m >= 8 && n >= m.saturating_mul(5) && n >= 256 {
                    Method::Sifting
                } else if m >= 2_000 && n >= 2_000 && model.nnz() >= 10_000 {
                    Method::Barrier
                } else {
                    Method::Dual
                }
            }
            explicit @ (Method::Dual | Method::Primal | Method::Sifting | Method::Barrier) => {
                explicit
            }
        }
    }

    /// Returns the ordered fallback attempts after `primary` fails to certify.
    pub(super) fn fallbacks(primary: Method) -> &'static [Attempt] {
        match primary {
            Method::Barrier | Method::Sifting | Method::Auto => &[
                Attempt {
                    method: Method::Dual,
                    should_tighten_tols: false,
                },
                Attempt {
                    method: Method::Primal,
                    should_tighten_tols: false,
                },
            ],
            Method::Dual => &[
                Attempt {
                    method: Method::Primal,
                    should_tighten_tols: false,
                },
                Attempt {
                    method: Method::Dual,
                    should_tighten_tols: true,
                },
            ],
            Method::Primal => &[Attempt {
                method: Method::Dual,
                should_tighten_tols: false,
            }],
        }
    }

    /// Builds a validated fallback policy for `attempt`, optionally tightening tolerances.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::InvalidPolicy`] if the adjusted policy fails validation.
    pub(super) fn fallback_policy(
        base: &SimplexPolicy,
        attempt: Attempt,
    ) -> Result<Option<SimplexPolicy>, crate::error::Error> {
        let mut next = base.with_method(attempt.method);
        if attempt.should_tighten_tols {
            if base.zero_tol() >= TIGHT_TOL {
                return Ok(None);
            }
            if base.primal_tol() <= TIGHT_TOL && base.dual_tol() <= TIGHT_TOL {
                return Ok(None);
            }
            let target_primal = if base.primal_tol() > TIGHT_TOL {
                TIGHT_TOL
            } else {
                base.primal_tol()
            };
            let target_dual = if base.dual_tol() > TIGHT_TOL {
                TIGHT_TOL
            } else {
                base.dual_tol()
            };
            next = next.with_primal_tol(target_primal)?;
            next = next.with_dual_tol(target_dual)?;
        }
        next.validate()?;
        Ok(Some(next))
    }
}
