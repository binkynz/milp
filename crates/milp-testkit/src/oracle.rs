//! Independent brute-force exact oracle and exact rational LP verifier over `milp_core` IR.
//!
//! Provides solver-agnostic specifications for small pure-integer, mixed-integer, indicator,
//! cardinality, and lexicographic multi-objective instances along with exact `BigRational`
//! verification for LP primal/dual optimality, Farkas infeasibility certificates, and recession
//! rays.

mod brute_force;
mod spec;
#[cfg(test)]
mod tests;
mod verify_lp;

pub use brute_force::{
    BruteForce, ContinuousResult, OracleOutcome, SubstitutedRow, advance_assignment,
    check_integer_assignment, check_integer_only_constraints, compare_ties_i64, eval_cardinality,
    eval_indicator_integer, eval_obj_i128, eval_obj_rational, eval_terms_i128, range_holds_i128,
    substitute_linear_row,
};
pub use spec::{
    CardinalitySpec, ColumnSpec, HoldSpec, IndicatorSpec, LpBoundCheck, ObjectiveSpec, RowSpec,
    SmallMilp, TieDirection, TieSpec,
};
pub use verify_lp::{
    OptimalLpWitness, verify_lp_infeasible_exact, verify_lp_optimal_exact, verify_lp_ray_exact,
};
