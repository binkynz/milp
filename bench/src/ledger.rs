//! Strongly typed deterministic benchmark [`Ledger`], [`Row`], [`Shape`], and [`Counts`].

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use milp_core::coord::OrigCol;
use milp_core::raw::{RawConstraint, RawProblem};

/// Canonical 19-column TSV header emitted by [`Ledger::save`].
pub const TSV_HEADER: &str = "suite\tinstance\tgroup\trows\tcols\tnnz\tmax_col_nnz\tstatus\tverdict\tcheck\tobjective\tbound\tpublished\twork\titers\trefactors\texact_solves\tnodes\tdetail";

crate::define_tag_enum! {
    /// Suite tag stored in a ledger row.
    pub enum SuiteTag {
        /// Netlib LP + Kennington suite.
        Netlib => "netlib",
        /// MIPLIB 2017 suite.
        Miplib => "miplib",
        /// Ad-hoc local MPS files.
        Files => "files",
    }
}

crate::define_tag_enum! {
    /// Solver outcome status recorded in a ledger row.
    pub enum Status {
        /// Optimal solution found and certified.
        Optimal => "optimal",
        /// Primal infeasibility proven.
        Infeasible => "infeasible",
        /// Primal unboundedness proven.
        Unbounded => "unbounded",
        /// Dual infeasibility detected without distinguishing infeasible from unbounded.
        DualInfeasible => "dual_infeasible",
        /// Cooperative limit stopped execution.
        Stopped => "stopped",
        /// Model could not be represented on the exact integer grid.
        Unrepresentable => "unrepresentable",
        /// Instance could not be loaded or parsed.
        Refused => "refused",
        /// Solver returned an unexpected error.
        Error => "error",
    }
}

impl Status {
    /// Returns `true` for proven terminal outcomes (`Optimal`, `Infeasible`, `Unbounded`).
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Optimal | Self::Infeasible | Self::Unbounded)
    }
}

crate::define_tag_enum! {
    /// Soundness and reference-agreement verdict recorded in a ledger row.
    pub enum Verdict {
        /// Independently verified and agreed with the published optimum.
        Exact => "exact",
        /// Independently verified with no contradiction against the reference (or no reference).
        Pass => "pass",
        /// Consistent with the reference but not closed.
        Open => "open",
        /// Stopped before reaching a terminal proof.
        Unsolved => "unsolved",
        /// Exceeded exact integer-grid scaling limits.
        Unrepresentable => "unrepresentable",
        /// Input file refused or unreadable.
        Refused => "refused",
        /// Verification rejected or contradicted the published reference.
        Wrong => "wrong",
        /// Unexpected solver error.
        Error => "error",
    }
}

crate::define_tag_enum! {
    /// Independent certificate check status recorded in a ledger row.
    pub enum CheckLevel {
        /// Independently verified over exact rationals.
        Exact => "exact",
        /// No certificate available to check.
        None => "none",
        /// Independent verification rejected the certificate.
        Failed => "failed",
    }
}

/// Constraint-matrix dimensions and sparsity of an original instance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shape {
    /// Original row count (including free rows).
    pub rows: usize,
    /// Original column count.
    pub cols: usize,
    /// Total nonzeros across non-free constraint rows, if known.
    pub nnz: Option<usize>,
    /// Maximum nonzero count in any single column across non-free rows, if known.
    pub max_col_nnz: Option<usize>,
}

impl Shape {
    /// Empty unknown shape.
    pub const EMPTY: Self = Self {
        rows: 0,
        cols: 0,
        nnz: None,
        max_col_nnz: None,
    };

    /// Computes exact dimensions and non-free sparsity directly from `raw`.
    #[must_use]
    pub fn of_raw(raw: &RawProblem) -> Self {
        let mut col_counts: BTreeMap<OrigCol, usize> = BTreeMap::new();
        let mut nnz = 0_usize;
        for (_, row) in raw.rows.iter() {
            if row.constraint == RawConstraint::Free {
                continue;
            }
            for (col, val) in &row.terms {
                if !val.is_zero() {
                    nnz = nnz.saturating_add(1);
                    *col_counts.entry(*col).or_insert(0) += 1;
                }
            }
        }
        Self {
            rows: raw.rows.len(),
            cols: raw.cols.len(),
            nnz: Some(nnz),
            max_col_nnz: Some(col_counts.values().copied().max().unwrap_or(0)),
        }
    }
}

/// Instance identity recorded in a ledger row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowIdentity {
    /// Benchmark suite tag.
    pub suite: SuiteTag,
    /// Instance name or file label.
    pub instance: String,
    /// Sub-suite group (or `"-"`).
    pub group: String,
}

/// Outcome, exact values, and diagnostic detail of a ledger row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowOutcome {
    /// Solver outcome status.
    pub status: Status,
    /// Reference/soundness verdict.
    pub verdict: Verdict,
    /// Independent exact checker result.
    pub check: CheckLevel,
    /// Objective value string (or `"-"`).
    pub objective: String,
    /// Dual bound string (or `"-"`).
    pub bound: String,
    /// Published reference string (or `"-"`).
    pub published: String,
    /// Single-line sanitized diagnostic detail (or `"-"`).
    pub detail: String,
}

/// Deterministic effort telemetry of a ledger row (zero wall-clock fields).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowStats {
    /// Priced deterministic raw work units.
    pub work: u64,
    /// Simplex/barrier iterations.
    pub iters: u64,
    /// Basis refactorizations.
    pub refactors: u64,
    /// Exact basis linear solves.
    pub exact_solves: u64,
    /// Branch-and-bound nodes (zero for pure LP).
    pub nodes: u64,
}

/// Complete deterministic benchmark ledger row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    /// Instance identity.
    pub id: RowIdentity,
    /// Original problem dimensions and sparsity.
    pub shape: Shape,
    /// Verified outcome and reference comparison.
    pub outcome: RowOutcome,
    /// Deterministic effort counters.
    pub stats: RowStats,
}

impl Row {
    /// Builds an unchecked error/refused/unrepresentable row with empty stats.
    #[must_use]
    pub fn failure(
        id: RowIdentity,
        shape: Shape,
        status: Status,
        verdict: Verdict,
        published: &str,
        detail: String,
    ) -> Self {
        Self {
            id,
            shape,
            outcome: RowOutcome {
                status,
                verdict,
                check: CheckLevel::None,
                objective: "-".to_owned(),
                bound: "-".to_owned(),
                published: published.to_owned(),
                detail,
            },
            stats: RowStats::default(),
        }
    }

    /// Returns `true` for soundness or unexpected solver errors.
    #[must_use]
    pub const fn is_wrong(&self) -> bool {
        matches!(self.outcome.verdict, Verdict::Wrong | Verdict::Error)
    }

    /// Returns `true` for certified `Exact` or `Pass` rows.
    #[must_use]
    pub const fn is_proven(&self) -> bool {
        matches!(self.outcome.verdict, Verdict::Exact | Verdict::Pass)
    }

    /// Returns `true` when an objective value is present.
    #[must_use]
    pub fn has_incumbent(&self) -> bool {
        self.outcome.objective != "-" && !self.outcome.objective.is_empty()
    }

    /// Returns `true` when a dual bound value is present.
    #[must_use]
    pub fn has_bound(&self) -> bool {
        self.outcome.bound != "-" && !self.outcome.bound.is_empty()
    }

    /// Formats this row as one tab-separated line matching [`TSV_HEADER`].
    #[must_use]
    pub fn to_tsv_line(&self) -> String {
        let nnz = self
            .shape
            .nnz
            .map_or_else(|| "-".to_owned(), |v| v.to_string());
        let max_col = self
            .shape
            .max_col_nnz
            .map_or_else(|| "-".to_owned(), |v| v.to_string());
        format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            self.id.suite,
            Self::sanitize(&self.id.instance),
            Self::sanitize(&self.id.group),
            self.shape.rows,
            self.shape.cols,
            nnz,
            max_col,
            self.outcome.status,
            self.outcome.verdict,
            self.outcome.check,
            self.outcome.objective,
            self.outcome.bound,
            self.outcome.published,
            self.stats.work,
            self.stats.iters,
            self.stats.refactors,
            self.stats.exact_solves,
            self.stats.nodes,
            Self::sanitize(&self.outcome.detail),
        )
    }

    /// Parses one TSV line emitted under [`TSV_HEADER`].
    ///
    /// # Panics
    ///
    /// Panics when the column count or any field value is invalid.
    #[must_use]
    pub fn parse_tsv_line(path: &str, line_num: usize, line: &str) -> Self {
        let fields: Vec<&str> = line.split('\t').collect();
        let [
            suite,
            instance,
            group,
            rows,
            cols,
            nnz,
            max_col_nnz,
            status,
            verdict,
            check,
            objective,
            bound,
            published,
            work,
            iters,
            refactors,
            exact_solves,
            nodes,
            detail,
        ] = fields.as_slice()
        else {
            panic!(
                "ledger `{path}` line {line_num}: expected 19 columns, found {}",
                fields.len()
            );
        };
        Self {
            id: RowIdentity {
                suite: SuiteTag::parse(suite).unwrap_or_else(|| {
                    panic!("ledger `{path}` line {line_num}: invalid suite `{suite}`")
                }),
                instance: (*instance).to_owned(),
                group: (*group).to_owned(),
            },
            shape: Shape {
                rows: Self::parse_num(path, line_num, rows, "rows"),
                cols: Self::parse_num(path, line_num, cols, "cols"),
                nnz: Self::parse_opt_usize(path, line_num, nnz, "nnz"),
                max_col_nnz: Self::parse_opt_usize(path, line_num, max_col_nnz, "max_col_nnz"),
            },
            outcome: RowOutcome {
                status: Status::parse(status).unwrap_or_else(|| {
                    panic!("ledger `{path}` line {line_num}: invalid status `{status}`")
                }),
                verdict: Verdict::parse(verdict).unwrap_or_else(|| {
                    panic!("ledger `{path}` line {line_num}: invalid verdict `{verdict}`")
                }),
                check: CheckLevel::parse(check).unwrap_or_else(|| {
                    panic!("ledger `{path}` line {line_num}: invalid check `{check}`")
                }),
                objective: (*objective).to_owned(),
                bound: (*bound).to_owned(),
                published: (*published).to_owned(),
                detail: (*detail).to_owned(),
            },
            stats: RowStats {
                work: Self::parse_num(path, line_num, work, "work"),
                iters: Self::parse_num(path, line_num, iters, "iters"),
                refactors: Self::parse_num(path, line_num, refactors, "refactors"),
                exact_solves: Self::parse_num(path, line_num, exact_solves, "exact_solves"),
                nodes: Self::parse_num(path, line_num, nodes, "nodes"),
            },
        }
    }

    fn sanitize(raw: &str) -> String {
        let cleaned: String = raw
            .chars()
            .map(|ch| match ch {
                '\t' | '\n' | '\r' => ' ',
                other => other,
            })
            .collect();
        let trimmed = cleaned.trim();
        if trimmed.is_empty() {
            "-".to_owned()
        } else {
            trimmed.to_owned()
        }
    }

    fn parse_num<T: std::str::FromStr>(path: &str, line_num: usize, raw: &str, field: &str) -> T
    where
        T::Err: std::fmt::Display,
    {
        raw.parse().unwrap_or_else(|err| {
            panic!("ledger `{path}` line {line_num}: invalid {field} `{raw}`: {err}")
        })
    }

    fn parse_opt_usize(path: &str, line_num: usize, raw: &str, field: &str) -> Option<usize> {
        if raw == "-" || raw.is_empty() {
            None
        } else {
            Some(Self::parse_num(path, line_num, raw, field))
        }
    }
}

/// Aggregate counters across a collection of [`Row`]s.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Total rows tallied.
    pub total: usize,
    /// Rows with `Verdict::Exact`.
    pub exact: usize,
    /// Rows with `Verdict::Pass`.
    pub pass: usize,
    /// Rows with `Verdict::Exact` or `Verdict::Pass`.
    pub proven: usize,
    /// Rows with a finite objective string.
    pub inc: usize,
    /// Rows with a finite dual bound string.
    pub bnd: usize,
    /// Rows with `Verdict::Wrong` or `Verdict::Error`.
    pub wrong: usize,
    /// Rows with `Verdict::Unsolved` or `Verdict::Open`.
    pub unsolved: usize,
    /// Rows with `Verdict::Unrepresentable`.
    pub unrepresentable: usize,
    /// Rows with `Verdict::Refused`.
    pub refused: usize,
    /// Saturating sum of deterministic work units.
    pub total_work: u64,
    /// Saturating sum of iterations.
    pub total_iters: u64,
}

impl Counts {
    /// Tallies aggregate counts across `rows`.
    #[must_use]
    pub fn tally<'a>(rows: impl IntoIterator<Item = &'a Row>) -> Self {
        let mut c = Self::default();
        for row in rows {
            c.total += 1;
            c.total_work = c.total_work.saturating_add(row.stats.work);
            c.total_iters = c.total_iters.saturating_add(row.stats.iters);
            if row.is_proven() {
                c.proven += 1;
            }
            if row.has_incumbent() {
                c.inc += 1;
            }
            if row.has_bound() {
                c.bnd += 1;
            }
            match row.outcome.verdict {
                Verdict::Exact => c.exact += 1,
                Verdict::Pass => c.pass += 1,
                Verdict::Unsolved | Verdict::Open => c.unsolved += 1,
                Verdict::Unrepresentable => c.unrepresentable += 1,
                Verdict::Refused => c.refused += 1,
                Verdict::Wrong | Verdict::Error => c.wrong += 1,
            }
        }
        c
    }
}

/// Ordered collection of deterministic benchmark [`Row`]s.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ledger {
    rows: Vec<Row>,
}

impl Ledger {
    /// Wraps `rows` into a [`Ledger`].
    #[must_use]
    pub const fn new(rows: Vec<Row>) -> Self {
        Self { rows }
    }

    /// Loads a TSV ledger from `path`.
    ///
    /// # Panics
    ///
    /// Panics if the file cannot be read or any line is malformed.
    #[must_use]
    pub fn load(path: &Path) -> Self {
        let text = fs::read_to_string(path)
            .unwrap_or_else(|err| panic!("failed to read ledger `{}`: {err}", path.display()));
        let label = path.display().to_string();
        let mut rows = Vec::new();
        let mut saw_header = false;
        for (idx, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if !saw_header && trimmed.starts_with("suite\t") {
                saw_header = true;
                continue;
            }
            rows.push(Row::parse_tsv_line(&label, idx + 1, line));
        }
        Self { rows }
    }

    /// Writes this ledger as a 19-column TSV file at `path`.
    ///
    /// # Panics
    ///
    /// Panics if directory creation or writing fails.
    pub fn save(&self, path: &Path) {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).unwrap_or_else(|err| {
                panic!("failed to create `{}`: {err}", parent.display());
            });
        }
        let mut out = String::from(TSV_HEADER);
        out.push('\n');
        for row in &self.rows {
            out.push_str(&row.to_tsv_line());
            out.push('\n');
        }
        fs::write(path, out)
            .unwrap_or_else(|err| panic!("failed to write ledger `{}`: {err}", path.display()));
    }

    /// Borrows the rows in ledger order.
    #[must_use]
    pub fn rows(&self) -> &[Row] {
        &self.rows
    }

    /// Computes aggregate [`Counts`] over all rows.
    #[must_use]
    pub fn counts(&self) -> Counts {
        Counts::tally(&self.rows)
    }

    /// Number of rows with `Wrong` or `Error` verdicts.
    #[must_use]
    pub fn wrong_count(&self) -> usize {
        self.rows.iter().filter(|row| row.is_wrong()).count()
    }

    /// Prints a formatted human-readable table and summary line to stdout.
    pub fn print_table(&self) {
        println!(
            "{:<24} {:<15} {:<15} {:<6} {:>14} {:>8} {:>9} {:>12} objective",
            "instance", "status", "verdict", "check", "work", "iters", "refactors", "exact_solves"
        );
        for row in &self.rows {
            println!(
                "{:<24} {:<15} {:<15} {:<6} {:>14} {:>8} {:>9} {:>12} {}",
                row.id.instance,
                row.outcome.status,
                row.outcome.verdict,
                row.outcome.check,
                row.stats.work,
                row.stats.iters,
                row.stats.refactors,
                row.stats.exact_solves,
                row.outcome.objective,
            );
        }
        let c = self.counts();
        println!(
            "summary: total={} exact={} pass={} unsolved={} unrepresentable={} refused={} \
             wrong={} total_work={} total_iters={}",
            c.total,
            c.exact,
            c.pass,
            c.unsolved,
            c.unrepresentable,
            c.refused,
            c.wrong,
            c.total_work,
            c.total_iters,
        );
    }
}
