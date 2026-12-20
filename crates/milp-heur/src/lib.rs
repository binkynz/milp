//! Deterministic primal heuristics, auxiliary sub-MIP neighborhoods, and ROI
//! scheduling for mixed-integer linear programming.
//!
//! Coordinates pre-LP, root, tree, and polishing heuristic families ([`heur`])
//! metered by deterministic work clocks over [`milp_model`] and
//! [`milp_simplex`].

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod heur;
