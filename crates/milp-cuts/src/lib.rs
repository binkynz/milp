//! Exact cutting-plane separators, generation-stamped cut pool synchronization,
//! and deterministic cut scheduling for mixed-integer linear programming.
//!
//! Builds valid inequalities ([`cuts`]) backed by exact arithmetic verification
//! and optional proof premise tracking over [`milp_model`].

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod cuts;
