//! Exact, deterministic mixed-integer linear programming presolve and lossless
//! postsolve replay.
//!
//! Reduces problem models ([`presolve`]) using exact arithmetic transformations
//! while recording invertible witness operations over [`milp_model`].

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod presolve;
