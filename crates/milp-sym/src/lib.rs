//! Exact symmetry detection, graph refinement, orbitope packing, and orbital
//! propagation for mixed-integer linear programming.
//!
//! Identifies structural column symmetries ([`symmetry`]) and derives valid
//! symmetry-breaking fixings and orbital reductions over [`milp_model`].

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod symmetry;
