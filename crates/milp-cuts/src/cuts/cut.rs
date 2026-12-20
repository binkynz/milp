//! Separator-specific domain and clique-sense predicates.
//!
//! The canonical cut and proof-premise IR types live in [`milp_model::kernel::cut`]
//! and [`milp_model::kernel::cut_proof`].

use milp_core::problem::column;
use milp_model::kernel::structure;

/// Checks whether a column has binary `{0, 1}` exact bounds at the current relaxation.
#[must_use]
pub fn is_binary_domain(col: &column::Column, sides: crate::cuts::exact::BoundSides) -> bool {
    col.integrality() == column::Integrality::Integer
        && sides.exact_lower() == Some(0)
        && sides.exact_upper() == Some(1)
}

/// Checks whether two binary literals satisfy a clique relation under `sense`.
#[must_use]
pub const fn is_exact_clique_sense(sense: structure::CliqueSense) -> bool {
    matches!(
        sense,
        structure::CliqueSense::AtMostOne | structure::CliqueSense::ExactlyOne
    )
}
