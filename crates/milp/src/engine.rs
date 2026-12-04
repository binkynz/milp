//! Internal solver engine plumbing bridging the public `milp` facade to `milp-simplex`,
//! `milp-core`, and `milp-search` without exposing internal crate types.

pub(crate) mod cert;
pub(crate) mod completion;
pub(crate) mod direct_lp;
pub(crate) mod lazy;
pub(crate) mod observer;
pub(crate) mod oracle;
pub(crate) mod polish;
pub(crate) mod runner;
pub(crate) mod settings;
pub(crate) mod unbounded;
