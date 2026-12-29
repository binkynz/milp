//! Type-composable, panic-fast deterministic benchmark harness for the `milp` workspace.
//!
//! Domain types own their invariants and compose directly along a strict downward DAG:
//! `{digest, emps}(0) <- {netlib_gen, reference}(1) <- catalog(2) <- cache(3) <- {ledger, diff}(4) <- lp(5) <- cli(6)`.
//!
//! Zero custom error enums, zero `String` errors, zero free functions, zero wall-clock reads,
//! and exact independent verification of every terminal certificate against both the compiled
//! simplex model and the original unscaled `RawProblem`.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![expect(
    clippy::panic,
    clippy::expect_used,
    reason = "unpublished dev benchmark CLI fails fast by panicking instead of maintaining an error enum"
)]

/// Generates `as_str`, `parse`, and `Display` for a string-tagged enum without `String` errors.
macro_rules! define_tag_enum {
    (
        $(#[$meta:meta])*
        pub enum $name:ident {
            $(
                $(#[$vmeta:meta])*
                $variant:ident => $label:literal
            ),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum $name {
            $(
                $(#[$vmeta])*
                $variant,
            )+
        }

        impl $name {
            /// Canonical lowercase name.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $label,)+
                }
            }

            /// Parses the canonical lowercase name.
            #[must_use]
            pub fn parse(raw: &str) -> Option<Self> {
                match raw {
                    $($label => Some(Self::$variant),)+
                    _ => None,
                }
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.as_str())
            }
        }
    };
}

pub(crate) use define_tag_enum;

pub mod cache;
pub mod catalog;
pub mod cli;
pub mod diff;
pub mod digest;
pub mod emps;
pub mod ledger;
pub mod lp;
pub mod netlib_gen;
pub mod reference;

use std::path::Path;

use milp_core::exec::WorkerCount;
use milp_format::mps::{ReadOptions, read_path, read_str};

use self::cache::Cache;
use self::catalog::{NetlibItem, Selector};
use self::cli::{Cli, Command, FetchArgs, FetchSuiteArg, RunArgs, SuiteArg};
use self::ledger::{Ledger, Row, RowIdentity, Shape, Status, SuiteTag, Verdict};
use self::lp::{Executor, FileSet, Instance, SolveSpec};
use self::reference::NetlibRef;

impl Cli {
    /// Executes the parsed benchmark command by composing the library types directly.
    ///
    /// # Panics
    ///
    /// Panics on invalid arguments, missing/corrupt fixtures, verification failures,
    /// disagreement, non-determinism, or failed regression gates.
    pub fn run(&self) {
        match &self.command {
            Command::Fetch(args) => Self::run_fetch(args),
            Command::Run(args) => Self::run_suite(args),
            Command::Diff(args) => {
                let base = Ledger::load(&args.base);
                let cand = Ledger::load(&args.cand);
                let diff = base.diff(&cand);
                println!("{diff}");
                args.gate().assert(&diff);
            }
            Command::Compare(args) => {
                let spec = args.solver.to_spec();
                let (label, lp) = args.instance.load();
                let (left, right) = args.mode.arms(*spec.policy());
                println!("{}", lp.compare(&label, left, right, &spec));
            }
            Command::Determinism(args) => {
                let spec = args.solver.to_spec();
                let (label, lp) = args.instance.load();
                let sample = lp.check_determinism(&label, &spec, args.runs);
                println!(
                    "{label}: deterministic across {} runs ({}, work={}, iters={}, refactors={}, exact_solves={})",
                    args.runs,
                    sample.verified,
                    sample.tallies.work.get(),
                    sample.tallies.iterations,
                    sample.tallies.refactorizations,
                    sample.tallies.exact_solves,
                );
            }
        }
    }

    fn run_fetch(args: &FetchArgs) {
        let cache = Cache::resolve(args.cache.as_deref());
        let selector = Selector::parse(args.only.as_deref());
        let report = match args.suite {
            FetchSuiteArg::Netlib => {
                let catalog = catalog::Netlib::load_or_default(args.manifest.as_deref());
                cache.fetch_netlib_all(&catalog.select(&selector))
            }
            FetchSuiteArg::Miplib => {
                let catalog = catalog::Miplib::load_or_default(args.manifest.as_deref());
                cache.fetch_miplib_all(&catalog.select(&selector))
            }
        };
        println!("{report}");
    }

    fn run_suite(args: &RunArgs) {
        let spec = args.solver.to_spec();
        let workers = match WorkerCount::new(args.workers) {
            Ok(count) => count,
            Err(err) => panic!("invalid --workers: {err}"),
        };
        let executor = Executor::new(workers);
        let ledger = match args.suite {
            SuiteArg::Miplib => panic!(
                "MIPLIB 2017 solving is not yet available because the v2 `milp` MILP engine is \
                 still a skeleton; use `fetch --suite miplib` to populate and verify the cache"
            ),
            SuiteArg::Netlib => {
                let catalog = catalog::Netlib::load_or_default(args.manifest.as_deref());
                let selected = catalog.select(&Selector::parse(args.only.as_deref()));
                assert!(!selected.is_empty(), "no Netlib instances matched filter");
                let dir = args
                    .data
                    .clone()
                    .unwrap_or_else(|| Cache::resolve(None).netlib_dir());
                Ledger::new(
                    executor.map(&selected, |item| Self::evaluate_netlib(item, &dir, &spec)),
                )
            }
            SuiteArg::Files => {
                let files = FileSet::discover(&args.paths);
                Ledger::new(executor.map(files.paths(), |path| Self::evaluate_file(path, &spec)))
            }
        };
        ledger.print_table();
        if let Some(out) = &args.out {
            ledger.save(out);
        }
        let wrong = ledger.wrong_count();
        assert_eq!(wrong, 0, "{wrong} wrong/error row(s)");
    }

    fn evaluate_netlib(item: &NetlibItem, dir: &Path, spec: &SolveSpec) -> Row {
        let id = RowIdentity {
            suite: SuiteTag::Netlib,
            instance: item.name.clone(),
            group: item.group.as_str().to_owned(),
        };
        let published = item.reference.as_ref().map_or("-", NetlibRef::printed);
        let Some(text) = Cache::try_load_netlib_from(dir, item) else {
            return Row::failure(
                id,
                Shape::EMPTY,
                Status::Refused,
                Verdict::Refused,
                published,
                format!("missing or corrupt fixture in `{}`", dir.display()),
            );
        };
        let raw = match read_str(&text, ReadOptions::default()) {
            Ok(r) => r,
            Err(err) => {
                return Row::failure(
                    id,
                    Shape::EMPTY,
                    Status::Refused,
                    Verdict::Refused,
                    published,
                    err.to_string(),
                );
            }
        };
        let shape = Shape::of_raw(&raw);
        match Instance::try_from_raw(raw) {
            Ok(lp) => lp.evaluate_row(id, spec, item.reference.as_ref()),
            Err(err) => Instance::scale_failure_row(id, shape, item.reference.as_ref(), &err),
        }
    }

    fn evaluate_file(path: &Path, spec: &SolveSpec) -> Row {
        let id = RowIdentity {
            suite: SuiteTag::Files,
            instance: path.display().to_string(),
            group: "-".to_owned(),
        };
        let raw = match read_path(path, ReadOptions::default()) {
            Ok(r) => r,
            Err(err) => {
                return Row::failure(
                    id,
                    Shape::EMPTY,
                    Status::Refused,
                    Verdict::Refused,
                    "-",
                    err.to_string(),
                );
            }
        };
        let shape = Shape::of_raw(&raw);
        match Instance::try_from_raw(raw) {
            Ok(lp) => lp.evaluate_row(id, spec, None),
            Err(err) => Instance::scale_failure_row(id, shape, None, &err),
        }
    }
}
