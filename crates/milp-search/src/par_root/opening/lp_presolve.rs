//! Whether presolving the opening relaxation as an LP can still pay for itself.

use milp_core::clock;
use milp_core::problem::column;

use crate::branch::state;

/// Fewest singleton columns worth an LP presolve, as one in this many of the rows or columns:
/// the reduction [`milp_model::lp_bridge::session::LpSession::presolve_warm_start`] asks for
/// before it solves the reduced LP.
const SINGLETON_SHARE: usize = 20;

/// Returns `true` when presolve has left the LP presolve nothing worth its several passes over
/// the matrix, charging the column scan to `clock`.
///
/// Both apply the same row, bound, and parallel reductions, so a problem that completed them
/// keeps only what integrality forbade: substituting singleton columns out of the relaxation.
pub(super) fn is_spent(ctx: &state::LevelContext, clock: &mut clock::DetClock) -> bool {
    if ctx.linear_presolve == state::LinearPresolve::Partial {
        return false;
    }
    let model = &ctx.problems.kernel_model;
    let cols = model.num_cols();
    clock.record_scan(cols);
    let singletons = (0..cols)
        .filter_map(|slot| u32::try_from(slot).ok())
        .filter(|&slot| model.col_linear_entries(column::Id::new(slot)).len() == 1)
        .count()
        .saturating_mul(SINGLETON_SHARE);

    singletons < cols && singletons < model.num_linear()
}
