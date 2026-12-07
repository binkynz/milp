//! Exact, deterministic linear programming (LP) and mixed-integer linear programming (MILP)
//! solver.
//!
//! `milp` solves pure linear programs, single-objective MILPs, and lexicographic multi-objective
//! MILPs using exact integer and rational arithmetic for every feasibility check, dual bound, cut,
//! pruning decision, ray, and solution witness. Floating point only steers basis and search
//! choices; every returned claim rests on exact arithmetic.
//!
//! Identical inputs and options without a wall-clock [`options::TimeLimit`] produce identical
//! search trajectories and solutions across runs and machines. Pure LPs constructed through
//! [`model::Builder`] automatically dispatch straight to the exact dual simplex engine with zero
//! branch-and-bound overhead.
//!
//! # Modules
//!
//! | Module | Purpose |
//! |---|---|
//! | [`model`] | Unified [`Builder`](model::Builder), immutable [`Model`](model::Model), validated [`Bounds`](model::Bounds), [`Range`](model::Range), [`LinearRange`](model::LinearRange), exact [`Scalar`](exact::Scalar) (`i64`, [`Rational`](exact::Rational), [`Decimal`](exact::Decimal)) variable bounds, rows, indicators, objectives, and hold rules |
//! | [`lp`] | Incremental warm-started exact LP [`Solver`](lp::Solver) over any [`Scalar`](exact::Scalar) with in-place row addition, trailed bound tightening, exact primals, duals, reduced costs, Farkas proofs, and recession rays |
//! | [`exact`] | Exact [`Rational`](exact::Rational), [`Decimal`](exact::Decimal), [`Scalar`](exact::Scalar), and lossless row-scaling helpers |
//! | [`options`] | Grouped [`Options`](options::Options) (`limits`, `strategy`, `runtime`, `level_overrides`), fluent [`LevelOptions`](options::LevelOptions) ([`UnsettledExactPolicy`](options::UnsettledExactPolicy)), [`CertifiedOptions`](options::CertifiedOptions), [`Budget`](options::Budget), checked value types, and compile-time literal macros |
//! | [`exec`] | Parallel execution policy ([`Execution`](exec::Execution), caller-owned [`ThreadPool`](exec::ThreadPool), [`CancelToken`](exec::CancelToken)) |
//! | [`solve`] | [`Outcome`](solve::Outcome), [`Status`](solve::Status), [`Solution`](solve::Solution), [`Ray`](solve::Ray), [`Stats`](solve::Stats), [`WarmStart`](solve::WarmStart), [`Observer`](solve::Observer) |
//! | [`check`] | Independent exact verification ([`check_model`](check::check_model), [`check_point`](check::check_point)) |
//! | [`lazy`] | [`LazyFamily`](lazy::LazyFamily), [`LazyCut`](lazy::LazyCut), [`LazyVerdict`](lazy::LazyVerdict), [`Point`](lazy::Point), [`RelaxedPoint`](lazy::RelaxedPoint) |
#![cfg_attr(
    feature = "vipr",
    doc = "| [`certificate`] | [`Certificate`](certificate::Certificate), [`LevelCertification`](certificate::LevelCertification), VIPR export (`write_vipr`, `write_dir`), and independent verifier (`verify_vipr`) |"
)]
#![cfg_attr(
    not(feature = "vipr"),
    doc = "| [`certificate`] | [`Certificate`](certificate::Certificate), [`LevelCertification`](certificate::LevelCertification) (enable feature `vipr` for `write_vipr`, `write_dir`, and `verify_vipr`) |"
)]
#![cfg_attr(
    feature = "mps",
    doc = "| [`mps`] | Exact `.mps` / `.mps.gz` parsing, scaling, solving, and rescaling (`load_str`, `load_file`, [`LoadedMps`](mps::LoadedMps)) |"
)]
#![cfg_attr(
    not(feature = "mps"),
    doc = "| `mps` | Enable feature `mps` for exact `.mps` / `.mps.gz` loading and solving |"
)]
//!
//! # Quick Start
//!
//! ```
//! use milp::{exact, model, options, solve};
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let mut b = model::Builder::new();
//!     let x = b.add_integer(0, 10)?;
//!     let y = b.add_continuous(0, 10)?;
//!     let z = b.add_binary()?;
//!
//!     b.add_le([(x, 2), (y, 1)], 14)?;
//!     b.add_ge([(x, 1), (y, 2), (z, -4)], 3)?;
//!     b.add_indicator(z, model::ActiveOn::Zero, [(x, 1)], model::LinearRange::le(0))?;
//!     b.set_objective(model::Sense::Maximize, [(x, 5), (y, 3), (z, -4)])?;
//!
//!     let outcome = b.build()?.solve(&options::Options::default())?;
//!     assert_eq!(outcome.status(), solve::Status::Optimal);
//!     assert_eq!(outcome.objective(), Some(&exact::Rational::from(36)));
//!     Ok(())
//! }
//! ```
//!
//! ## Exact Decimal, Rational, and Fluent Level Options
//!
//! ```
//! use std::str::FromStr as _;
//!
//! use milp::{exact, model, options, solve};
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let mut b = model::Builder::new();
//!     let x = b.add_continuous(exact::Decimal::from_str("0.5")?, exact::Decimal::from_str("10.0")?)?;
//!     let y = b.add_continuous(0, 10)?;
//!
//!     b.add_range(
//!         [
//!             (x, exact::Decimal::from_str("0.5")?),
//!             (y, exact::Decimal::from_str("0.5")?),
//!         ],
//!         exact::Decimal::from_str("1.5")?,
//!         exact::Decimal::from_str("4.0")?,
//!     )?;
//!     let l0 = b.add_level(
//!         model::Sense::Minimize,
//!         [(x, exact::Rational::new(1, 2)?), (y, exact::Rational::from(1))],
//!         exact::Rational::zero(),
//!         model::HoldRule::Exact,
//!     )?;
//!
//!     let opts = options::Options::default().with_level_override(
//!         l0,
//!         options::LevelOptions::new()
//!             .with_cuts(options::Cuts::Standard)
//!             .with_unsettled_exact(options::UnsettledExactPolicy::Stop),
//!     );
//!     let outcome = b.build()?.solve(&opts)?;
//!     assert_eq!(outcome.status(), solve::Status::Optimal);
//!     assert_eq!(
//!         outcome.objective().and_then(exact::Rational::to_decimal_string).as_deref(),
//!         Some("1.5"),
//!     );
//!     Ok(())
//! }
//! ```
//!
//! # Features
//!
#![cfg_attr(
    feature = "vipr",
    doc = "- `vipr`: enables [`Certificate::write_vipr`](certificate::Certificate::write_vipr), [`Certificate::write_dir`](certificate::Certificate::write_dir), and [`certificate::verify_vipr`] for independently checkable VIPR 1.0 proofs."
)]
#![cfg_attr(
    not(feature = "vipr"),
    doc = "- `vipr`: enables `Certificate::write_vipr`, `Certificate::write_dir`, and `certificate::verify_vipr` for independently checkable VIPR 1.0 proofs."
)]
#![cfg_attr(
    feature = "mps",
    doc = "- `mps`: enables the [`mps`] module for exact `.mps` and `.mps.gz` parsing, solving, and rescaling."
)]
#![cfg_attr(
    not(feature = "mps"),
    doc = "- `mps`: enables the `mps` module for exact `.mps` and `.mps.gz` parsing, solving, and rescaling."
)]
#![cfg_attr(
    feature = "num-rational-interop",
    doc = "- `num-rational-interop`: enables lossless `From` conversions between [`exact::Rational`] and `num_rational::BigRational`."
)]
#![cfg_attr(
    not(feature = "num-rational-interop"),
    doc = "- `num-rational-interop`: enables lossless `From` conversions between `exact::Rational` and `num_rational::BigRational`."
)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

#[doc(hidden)]
pub mod __private;
pub mod certificate;
pub mod check;
pub mod exact;
pub mod exec;
pub mod lazy;
pub mod lp;
pub mod model;
#[cfg(feature = "mps")]
#[cfg_attr(docsrs, doc(cfg(feature = "mps")))]
pub mod mps;
pub mod options;
pub mod solve;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
