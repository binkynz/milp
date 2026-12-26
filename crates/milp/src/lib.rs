//! Exact, deterministic linear programming (LP) and mixed-integer linear programming (MILP)
//! solver.
//!
//! `milp` solves pure linear programs, single-objective MILPs, and lexicographic multi-objective
//! MILPs using exact integer and rational arithmetic for every feasibility check, dual bound, cut,
//! pruning decision, ray, and solution witness. Floating point only steers basis and search
//! heuristics; every returned claim rests on exact arithmetic.
//!
//! Identical inputs and options without a wall-clock [`options::TimeLimit`] produce bit-identical
//! search trajectories and solutions across runs and machines.
//!
//! # Modules
//!
//! | Module | Purpose |
//! |---|---|
//! | [`prelude`] | Ergonomic imports (`Model`, `BuiltModel`, `Options`, `Outcome`, `Solution`, `Rational`, `Decimal`, `Error`, `constraint!`) |
//! | [`model`] | Mutable [`Model`](model::Model) DSL (`int_var`, `bin_var`, `real_var`, `+`/`-`/`*` operators, `constrain`, `indicator`, `cardinality`, `minimize`/`maximize`/`add_level`), [`constraint!`], and immutable [`BuiltModel`](model::BuiltModel) |
//! | [`outcome`] | Strongly typed [`Outcome`](outcome::Outcome) (`Optimal`, `Feasible`, `Infeasible`, `Unbounded`, `Unknown`), exact [`Solution`](outcome::Solution), [`Ray`](outcome::Ray), [`WarmStart`](outcome::WarmStart), [`Observer`](outcome::Observer), and [`Stats`](outcome::Stats) |
//! | [`options`] | User-intent [`Options`](options::Options), [`Limits`](options::Limits), [`Emphasis`](options::Emphasis), [`ByteLimit`](options::ByteLimit), [`Seed`](options::Seed), [`LevelOptions`](options::LevelOptions), [`UnsettledPolicy`](options::UnsettledPolicy), [`Certification`](options::Certification), and compile-time macros |
//! | [`lp`] | Incremental warm-started exact LP [`LpSolver`](lp::LpSolver) and [`LpModel`](lp::LpModel) over dual simplex + exact scaling |
//! | [`exact`] | Exact [`Rational`](exact::Rational), [`Decimal`](exact::Decimal), [`Scalar`](exact::Scalar), and rational row scaling |
//! | [`exec`] | Caller-owned bounded [`ThreadPool`](exec::ThreadPool), [`Execution`](exec::Execution), and [`CancelToken`](exec::CancelToken) |
//! | [`lazy`] | Deterministic [`LazyCallback`](lazy::LazyCallback), [`LazyCut`](lazy::LazyCut), and [`LazyVerdict`](lazy::LazyVerdict) |
//! | [`check`] | Independent exact verification ([`check_model`](check::check_model), [`check_point`](check::check_point), [`check_ray`](check::check_ray), [`check_outcome`](check::check_outcome)) |
//! | [`certificate`] | Certification status ([`Certificate`](certificate::Certificate)) and optional VIPR 1.0 export/verifier (`vipr` feature) |
#![cfg_attr(
    feature = "mps",
    doc = "| [`mps`] | Exact `.mps` / `.mps.gz` loading, scaling, solving, and checking ([`LoadedMps`](mps::LoadedMps)) |"
)]
#![cfg_attr(
    not(feature = "mps"),
    doc = "| `mps` | Enable Cargo feature `mps` for exact `.mps` / `.mps.gz` loading and solving |"
)]
//!
//! # Quick Start
//!
//! ```
//! use milp::prelude::*;
//!
//! fn main() -> Result<(), milp::Error> {
//!     let mut m = Model::new();
//!     let x = m.int_var(0..=10)?;
//!     let y = m.real_var(0.0..=10.0)?;
//!     let z = m.bin_var()?;
//!
//!     m.constrain(constraint!(2 * x + y <= 14))?;
//!     m.constrain((x + 2 * y - 4 * z).ge(3))?;
//!     m.constrain(constraint!(z == 0 => x <= 0))?;
//!     m.maximize(5 * x + 3 * y - 4 * z)?;
//!
//!     match m.build()?.solve(&Options::default())? {
//!         Outcome::Optimal(opt) => {
//!             assert_eq!(opt.objective(), &Rational::from(36));
//!             assert_eq!(opt.get(z), Some(&Rational::ONE));
//!         }
//!         other => panic!("expected optimal outcome, got {other:?}"),
//!     }
//!     Ok(())
//! }
//! ```

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

#[doc(hidden)]
pub mod __private;
pub mod certificate;
pub mod check;
mod error;
pub mod exact;
pub mod exec;
pub mod lazy;
pub mod lp;
pub mod model;
#[cfg(feature = "mps")]
#[cfg_attr(docsrs, doc(cfg(feature = "mps")))]
pub mod mps;
pub mod options;
pub mod outcome;

pub use self::error::Error;

/// Commonly used types and macros for formulating and solving models with `milp`.
///
/// Generic names such as `Error` and individual outcome structs are intentionally left qualified
/// (`milp::Error`, `outcome::Outcome::Optimal`) to avoid shadowing caller types.
pub mod prelude {
    pub use crate::constraint;
    pub use crate::exact::{Decimal, Rational};
    pub use crate::model::{
        BuiltModel, CardinalitySense, HoldRule, IndicatorMode, LinearExpr, Model, Sense,
        TieDirection, Var,
    };
    pub use crate::options::{Emphasis, Limits, Options};
    pub use crate::outcome::{Outcome, Solution};
}

#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
struct ReadmeDoctests;

/// Builds a linear or indicator constraint from infix syntax:
///
/// - Linear: `<lhs> <= <rhs>`, `<lhs> >= <rhs>`, `<lhs> == <rhs>`
/// - Forward indicator (`If`): `<var> == 0 => <linear>`, `<var> == 1 => <linear>`
/// - Reverse indicator (`OnlyIf`): `<var> == 0 <- <linear>`, `<var> == 1 <- <linear>`
///   (`<linear>` holding forces the trigger to hold; the converse is not enforced)
/// - Biconditional indicator (`Iff`): `<var> == 0 <=> <linear>`, `<var> == 1 <=> <linear>`
///
/// ```
/// use milp::{constraint, model};
///
/// let mut m = model::Model::new();
/// let x = m.int_var(0..=10).unwrap();
/// let y = m.int_var(0..=10).unwrap();
/// let z = m.bin_var().unwrap();
/// m.constrain(constraint!(2 * x + y <= 14)).unwrap();
/// m.constrain(constraint!(z == 0 => x <= 0)).unwrap();
/// m.constrain(constraint!(z == 1 => 2 * x + y >= 5)).unwrap();
/// m.constrain(constraint!(z == 1 <=> x >= 1)).unwrap();
/// m.constrain(constraint!(z == 1 <- y >= 2)).unwrap();
/// ```
#[macro_export]
macro_rules! constraint {
    (@trigger @acc [$($var:tt)+] == 0) => {
        $crate::model::Var::is_zero($($var)+)
    };
    (@trigger @acc [$($var:tt)+] == 1) => {
        $crate::model::Var::is_one($($var)+)
    };
    (@trigger @acc [$($bad:tt)*]) => {
        compile_error!("indicator trigger must be `<var> == 0` or `<var> == 1`")
    };
    (@trigger @acc [$($var:tt)*] $head:tt $($tail:tt)*) => {
        $crate::constraint!(@trigger @acc [$($var)* $head] $($tail)*)
    };
    (@trigger $($tokens:tt)+) => {
        $crate::constraint!(@trigger @acc [] $($tokens)+)
    };
    (@split [] <= $($rhs:tt)*) => {
        compile_error!("missing left-hand linear expression before `<=`")
    };
    (@split [] >= $($rhs:tt)*) => {
        compile_error!("missing left-hand linear expression before `>=`")
    };
    (@split [] == $($rhs:tt)*) => {
        compile_error!("missing left-hand linear expression before `==`")
    };
    (@split [$($lhs:tt)+] <= $($rhs:tt)+) => {
        $crate::model::LinearExpr::from($($lhs)+).le($($rhs)+)
    };
    (@split [$($lhs:tt)+] >= $($rhs:tt)+) => {
        $crate::model::LinearExpr::from($($lhs)+).ge($($rhs)+)
    };
    (@split [$($lhs:tt)+] == $($rhs:tt)+) => {
        $crate::model::LinearExpr::from($($lhs)+).eq($($rhs)+)
    };
    (@split [$($lhs:tt)*] $head:tt $($tail:tt)*) => {
        $crate::constraint!(@split [$($lhs)* $head] $($tail)*)
    };
    (@split [$($bad:tt)*]) => {
        compile_error!("linear constraint must contain `<=`, `>=`, or `==`")
    };
    (@imp [] => $($rhs:tt)*) => {
        compile_error!("missing binary trigger before `=>`")
    };
    (@imp [$($lhs:tt)+] =>) => {
        compile_error!("missing consequence linear constraint after `=>`")
    };
    (@imp [$($lhs:tt)+] => $($rhs:tt)+) => {
        $crate::constraint!(@trigger $($lhs)+).implies($crate::constraint!(@split [] $($rhs)+))
    };
    (@imp [] <=> $($rhs:tt)*) => {
        compile_error!("missing binary trigger before `<=>`")
    };
    (@imp [$($lhs:tt)+] <=>) => {
        compile_error!("missing consequence linear constraint after `<=>`")
    };
    (@imp [$($lhs:tt)+] <=> $($rhs:tt)+) => {
        $crate::constraint!(@trigger $($lhs)+).iff($crate::constraint!(@split [] $($rhs)+))
    };
    (@imp [] <- $($rhs:tt)*) => {
        compile_error!("missing binary trigger before `<-`")
    };
    (@imp [$($lhs:tt)+] <-) => {
        compile_error!("missing condition linear constraint after `<-`")
    };
    (@imp [$($lhs:tt)+] <- $($rhs:tt)+) => {
        $crate::constraint!(@trigger $($lhs)+).only_if($crate::constraint!(@split [] $($rhs)+))
    };
    (@imp [$($lhs:tt)*] $head:tt $($tail:tt)*) => {
        $crate::constraint!(@imp [$($lhs)* $head] $($tail)*)
    };
    (@imp [$($all:tt)+]) => {
        $crate::constraint!(@split [] $($all)+)
    };
    ($($tokens:tt)+) => {
        $crate::constraint!(@imp [] $($tokens)+)
    };
}

/// Validates a deterministic work-unit literal (`WorkUnits::MIN..=WorkUnits::MAX`) at compile time.
#[macro_export]
macro_rules! work_units {
    ($units:literal) => {
        $crate::__private::work_units($units)
    };
}

/// Validates a wall-clock safety-net [`options::TimeLimit`] literal at compile time
/// (`10 s`, `500 ms`, `2 m`, `1 h`).
#[macro_export]
macro_rules! time_limit {
    ($ms:literal ms) => {
        $crate::__private::time_limit_millis($ms)
    };
    ($secs:literal s) => {
        $crate::__private::time_limit_secs($secs)
    };
    ($mins:literal m) => {
        $crate::__private::time_limit_mins($mins)
    };
    ($hours:literal h) => {
        $crate::__private::time_limit_hours($hours)
    };
}

/// Validates a branch-and-bound [`options::ByteLimit`] literal at compile time
/// (`64 MiB`, `2 GiB`).
#[macro_export]
macro_rules! tree_memory {
    ($mib:literal MiB) => {
        $crate::__private::tree_memory_mib($mib)
    };
    ($gib:literal GiB) => {
        $crate::__private::tree_memory_gib($gib)
    };
}

/// Validates a proof buffer [`options::ByteLimit`] literal at compile time
/// (`32 MiB`, `1 GiB`).
#[macro_export]
macro_rules! proof_memory {
    ($mib:literal MiB) => {
        $crate::__private::proof_memory_mib($mib)
    };
    ($gib:literal GiB) => {
        $crate::__private::proof_memory_gib($gib)
    };
}

/// Validates a rational hold [`options::ToleranceRatio`] literal (`num / den`) at compile time.
#[macro_export]
macro_rules! tolerance_ratio {
    ($num:literal / $den:literal) => {
        $crate::__private::tolerance_ratio($num, $den)
    };
}
