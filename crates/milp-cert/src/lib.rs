//! Exact proof DAG stitching, leaf dual/Farkas derivation, and iterative
//! VIPR 1.0 certificate emission for mixed-integer linear programming.
//!
//! Produces independently verifiable proof certificates ([`cert`]) anchored to
//! canonical search nodes and exact rational premises over [`milp_model`] and
//! [`milp_format`] (VIPR support only, with no compression dependencies).

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod cert;
