//! Exact arithmetic foundation for certified linear and mixed-integer programming.
//!
//! `milp-exact` provides zero-dependency default primitives for exact integer and
//! rational computation, with an opt-in arbitrary-precision tier behind the
//! `bigint` feature:
//!
//! - **Wide and vast fixed-width arithmetic**: checked and widening signed/unsigned
//!   multi-word integer kernels used on hot LP and propagation paths without heap
//!   allocation.
//! - **Optional `bigint` tier**: feature-gated arbitrary-precision fallback when
//!   intermediate values exceed fixed-width bounds.
//! - **Single `Rational` representation**: canonical reduced exact rational type
//!   shared across simplex certification, presolve, cut generation, and proof
//!   emission so conversions cannot silently drift or round.
//! - **Exact linear solves**: sparse Markowitz elimination-form factorization paired
//!   with Dixon *p*-adic lifting for exact rational basis solves and Farkas
//!   certificate reconstruction.
//! - **Formal proof readiness**: core fixed-width arithmetic invariants are structured
//!   for bounded model checking with Kani.
//!
//! # References
//!
//! - H. M. Markowitz (1957), "The Elimination Form of the Inverse and Its Application
//!   to Linear Programming", *Management Science*.
//! - J. D. Dixon (1982), "Exact Solution of Linear Equations Using *p*-adic
//!   Expansions", *Numerische Mathematik*.

#![deny(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]
