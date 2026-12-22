//! Simplex method of the next projection solve, chosen by what moved since the last one.

use milp_model::lp_bridge::direct;
use milp_simplex::{policy as simplex_policy, session as simplex_session, solve};

/// What moved on a projection session since the solve its basis comes from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum ProjectionDispatch {
    /// Coefficients of the distance objective at most, which the configured method takes.
    #[default]
    Configured,
    /// The whole distance objective. It leaves the basis far from dual feasible, which on boxed
    /// columns the dual simplex repairs by bound flips instead of primal pivots.
    FreshObjective,
    /// Column bounds, which may leave the basis primal infeasible: the engine picks its repair.
    MovedBounds,
}

impl ProjectionDispatch {
    /// Puts `simplex` under the method this calls for while the guard lives. Replacing or
    /// activating an objective and loading a basis depend on the method as a solve does.
    pub(super) fn engage(
        self,
        simplex: &mut simplex_session::Session,
    ) -> Result<simplex_session::MethodGuard<'_>, direct::DirectError> {
        let method = match self {
            ProjectionDispatch::Configured => simplex.policy().dispatch.method,
            ProjectionDispatch::FreshObjective => simplex_policy::Method::Dual,
            ProjectionDispatch::MovedBounds => simplex_policy::Method::Auto,
        };
        simplex
            .with_method(method)
            .map_err(|err| solve::Error::Invariant(err).into())
    }
}
