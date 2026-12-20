//! Deterministic branch-and-bound, variable branching rules, node selection,
//! and lexicographic search orchestration for mixed-integer linear programming.
//!
//! Combines branching and search-tree state management ([`branch`]) with root
//! racing, parallel epoch-barrier orchestration, restarts, and multi-level hold
//! coordination ([`search`]) over [`milp_model`], [`milp_presolve`],
//! [`milp_cuts`], [`milp_sym`], [`milp_heur`], and optionally [`milp_cert`].

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod branch;
pub mod search;
