//! Paired benchmark ledger comparison (`milp-bench diff`) and regression gates.

mod eval;
mod gate;
mod report;

use std::fs;
use std::path::Path;
use std::process::ExitCode;

/// Aggregate summary counters across a paired set of benchmark rows.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SummaryCounts {
    /// Total rows tallied.
    pub total: usize,
    /// Rows with `verdict == "exact"`.
    pub exact: usize,
    /// Rows with `verdict == "exact"` or `"pass"`.
    pub proven: usize,
    /// Rows with a finite primal objective.
    pub inc: usize,
    /// Rows with a finite dual bound.
    pub bnd: usize,
    /// Rows with `verdict == "wrong"` or `"error"`.
    pub wrong: usize,
    /// Rows with `timeout` status/verdict.
    pub timeout: usize,
    /// Cumulative settled lexicographic levels across rows.
    pub levels_done: usize,
}

impl SummaryCounts {
    /// Creates zeroed [`SummaryCounts`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            total: 0,
            exact: 0,
            proven: 0,
            inc: 0,
            bnd: 0,
            wrong: 0,
            timeout: 0,
            levels_done: 0,
        }
    }

    pub(super) fn tally(rows: &[&crate::BenchRow]) -> Self {
        let mut c = Self {
            total: rows.len(),
            ..Self::new()
        };
        for r in rows {
            if r.outcome.verdict == "exact" {
                c.exact += 1;
            }
            if matches!(r.outcome.verdict.as_str(), "exact" | "pass") {
                c.proven += 1;
            }
            if r.anytime.has_incumbent
                || (r.outcome.objective != "-" && !r.outcome.objective.is_empty())
            {
                c.inc += 1;
            }
            if r.outcome.bound != "-" && !r.outcome.bound.is_empty() {
                c.bnd += 1;
            }
            if r.is_wrong() {
                c.wrong += 1;
            }
            if r.outcome.verdict == "timeout" || r.outcome.status == "timeout" {
                c.timeout += 1;
            }
            c.levels_done = c.levels_done.saturating_add(r.anytime.levels_done);
        }
        c
    }
}

/// Parses a unified benchmark TSV ledger file into [`crate::BenchRow`] entries.
pub fn read_tsv(path: &Path) -> Result<Vec<crate::BenchRow>, crate::BenchError> {
    let text = fs::read_to_string(path).map_err(|source| crate::BenchError::Io {
        path: path.display().to_string(),
        source,
    })?;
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
        rows.push(crate::BenchRow::parse_tsv_line(line, idx + 1)?);
    }

    Ok(rows)
}

/// Regression gate applied by [`evaluate_diff`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Gate {
    /// Report paired metrics without asserting a suite gate.
    #[default]
    None,
    /// Enforce Netlib exact-count and no-loss regression checks.
    Netlib,
    /// Enforce MIPLIB proven/incumbent/bounded/wrong regression checks (zero incumbent drop).
    Miplib,
    /// Enforce MIPLIB regression checks allowing up to `max_inc_drop` lost incumbents.
    MiplibWithIncDrop {
        /// Maximum allowed drop in incumbent count.
        max_inc_drop: usize,
    },
    /// Enforce panel regression checks (hard-fails on `wrong > 0`, `proven` drop, or `bnd` drop;
    /// allows up to `max_inc_drop` lost incumbents only when `proven` strictly increases or
    /// `dual_wl.wins > dual_wl.losses` and `gap.geomean_gap_ratio < 0.99`).
    Panel {
        /// Maximum allowed drop in incumbent count when compensated by proven/dual/gap gains.
        max_inc_drop: usize,
    },
    /// Enforce smooth aggregate low-budget regression gate across permutations.
    LowBudget,
    /// Enforce statistical development gate for multi-permutation dev panels and root-only sweeps.
    ///
    /// Hard-fails on `wrong > 0`, status/objective flips, `bnd` drops, non-finite `gap_integral`,
    /// co-moving gap regressions (`gap_integral > 1.015x` and `geomean_gap_ratio > 1.015x`), or
    /// standalone terminal gap regressions (`geomean_gap_ratio > 1.05x`). Allows up to
    /// `max_inc_drop` (default `max(1, base_inc / 100)`) lost incumbents only when compensated by
    /// `proven`, `gap_integral`, `Dual W/L` + `geomean_gap_ratio`, or `published_dual_gap` gains,
    /// and allows at most 1 proven drop on multi-permutation runs when both `gap_integral` and
    /// `geomean_gap_ratio` improve by at least 1%.
    Dev {
        /// Optional override for maximum allowed incumbent count drop.
        max_inc_drop: Option<usize>,
    },
}

/// Wall-clock timing comparison over instances verified `exact` in both ledgers.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExactComparison {
    /// Number of paired instances verified `exact` in both ledgers.
    pub count: usize,
    /// Total base wall-clock milliseconds across commonly exact instances.
    pub base_ms: u128,
    /// Total candidate wall-clock milliseconds across commonly exact instances.
    pub cand_ms: u128,
    /// Shifted geometric mean wall-clock ratio across commonly exact instances.
    pub geomean_ratio: f64,
}

/// Objective or dual-bound win/loss tally over paired instances with finite numeric values.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WinLossComparison {
    /// Number of paired instances where both base and candidate reported a finite numeric value.
    pub common: usize,
    /// Number of paired instances where candidate strictly improved over baseline beyond tolerance.
    pub wins: usize,
    /// Number of paired instances where candidate strictly regressed from baseline beyond tolerance.
    pub losses: usize,
}

impl WinLossComparison {
    /// Number of common instances within the tie tolerance.
    #[must_use]
    pub const fn ties(&self) -> usize {
        self.common.saturating_sub(self.wins + self.losses)
    }
}

/// Relative optimality-gap comparison across paired rows having both objective and bound in both
/// base and candidate ledgers.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GapComparison {
    /// Number of paired rows having finite objective and bound in both ledgers.
    pub common: usize,
    /// Arithmetic mean relative gap `|obj - bnd| / max(1.0, |obj|)` across baseline pairs.
    pub mean_base_gap: f64,
    /// Arithmetic mean relative gap `|obj - bnd| / max(1.0, |obj|)` across candidate pairs.
    pub mean_cand_gap: f64,
    /// Shifted geometric mean gap ratio `(cand_gap + 0.01) / (base_gap + 0.01)` across common pairs.
    pub geomean_gap_ratio: f64,
}

/// Dual-bound gap to the published optimal value (`|opt - bound| / max(1.0, |opt|)`) across
/// paired rows with a finite dual bound in both ledgers and a published `opt:<val>` reference.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DualGapComparison {
    /// Number of paired rows with finite bounds in both ledgers and a published `opt:<val>`.
    pub common: usize,
    /// Arithmetic mean `|opt - bound| / max(1.0, |opt|)` across baseline pairs.
    pub mean_base_gap: f64,
    /// Arithmetic mean `|opt - bound| / max(1.0, |opt|)` across candidate pairs.
    pub mean_cand_gap: f64,
    /// Shifted geometric mean ratio `(cand_gap + 0.01) / (base_gap + 0.01)` across common pairs.
    pub geomean_ratio: f64,
}

/// Paired comparison of an anytime integral (`gap_integral` or `primal_integral`) over `[0, 1]`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IntegralComparison {
    /// Number of paired rows where both base and candidate reported the integral.
    pub common: usize,
    /// Arithmetic mean across baseline pairs.
    pub mean_base: f64,
    /// Arithmetic mean across candidate pairs.
    pub mean_cand: f64,
    /// Shifted geometric mean ratio `(cand + 1e-3) / (base + 1e-3)` across common pairs.
    pub geomean_ratio: f64,
    /// Count of pairs where candidate strictly improved (lower integral by `> 1e-8`).
    pub better: usize,
    /// Count of pairs within tie tolerance (`<= 1e-8`).
    pub same: usize,
    /// Count of pairs where candidate strictly regressed (higher integral by `> 1e-8`).
    pub worse: usize,
}

/// Paired comparison of online tree-size estimate progress and error when present.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TreeEstimateComparison {
    /// Number of paired rows where both base and candidate reported `tree_progress_final`.
    pub progress_common: usize,
    /// Arithmetic mean `tree_progress_final` across baseline pairs.
    pub mean_base_progress: f64,
    /// Arithmetic mean `tree_progress_final` across candidate pairs.
    pub mean_cand_progress: f64,
    /// Number of paired rows where both base and candidate reported `tree_estimate_error`.
    pub error_common: usize,
    /// Arithmetic mean `tree_estimate_error` across baseline pairs.
    pub mean_base_error: f64,
    /// Arithmetic mean `tree_estimate_error` across candidate pairs.
    pub mean_cand_error: f64,
    /// Count of pairs where candidate reduced `tree_estimate_error` by `> 1e-8`.
    pub error_better: usize,
    /// Count of pairs with `tree_estimate_error` within tie tolerance (`<= 1e-8`).
    pub error_same: usize,
    /// Count of pairs where candidate increased `tree_estimate_error` by `> 1e-8`.
    pub error_worse: usize,
}

/// Aggregate deterministic work, level-adjusted gap, anytime integrals, tree estimate, and root
/// phase-share comparison.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AnytimeComparison {
    /// Total baseline deterministic work units across paired rows.
    pub base_work: u128,
    /// Total candidate deterministic work units across paired rows.
    pub cand_work: u128,
    /// Shifted geometric mean work ratio `(cand + 1000) / (base + 1000)` across paired rows.
    pub geomean_work_ratio: f64,
    /// Number of comparable pairs contributing to `level_adjusted_gap_ratio`.
    pub level_gap_common: usize,
    /// Level-adjusted shifted geometric mean relative gap ratio across comparable pairs.
    pub level_adjusted_gap_ratio: f64,
    /// Mean root heuristic work share (%) on candidate rows with phase telemetry.
    pub cand_mean_root_heur_pct: Option<f64>,
    /// Mean root LP work share (%) on candidate rows with phase telemetry.
    pub cand_mean_root_lp_pct: Option<f64>,
    /// Paired primal-dual gap integral comparison when present.
    pub gap_integral: IntegralComparison,
    /// Paired primal integral comparison when present.
    pub primal_integral: IntegralComparison,
    /// Paired tree-size estimate progress and error comparison when present.
    pub tree_estimate: TreeEstimateComparison,
}

/// Per-instance aggregation across multi-permutation paired rows.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PermutationInstanceAggregate {
    /// Benchmark suite (`"netlib"`, `"miplib"`, `"multilevel"`, or `"canary"`).
    pub suite: String,
    /// Base instance name (with any `#p<k>` permutation suffix stripped).
    pub instance: String,
    /// Number of paired permutation rows aggregated for this instance.
    pub count: usize,
    /// Baseline rows verified `exact` or `pass`.
    pub base_proven: usize,
    /// Candidate rows verified `exact` or `pass`.
    pub cand_proven: usize,
    /// Baseline rows with a finite primal objective.
    pub base_inc: usize,
    /// Candidate rows with a finite primal objective.
    pub cand_inc: usize,
    /// Baseline rows with a finite dual bound.
    pub base_bnd: usize,
    /// Candidate rows with a finite dual bound.
    pub cand_bnd: usize,
    /// Mean baseline wall-clock milliseconds across the paired permutations.
    pub base_mean_wall_ms: f64,
    /// Mean candidate wall-clock milliseconds across the paired permutations.
    pub cand_mean_wall_ms: f64,
    /// Mean baseline relative gap across baseline permutations having both objective and bound.
    pub base_mean_gap: Option<f64>,
    /// Mean candidate relative gap across candidate permutations having both objective and bound.
    pub cand_mean_gap: Option<f64>,
}

/// Gains, losses, objective/feasibility flips, budget overruns, and gate violations collected by
/// [`evaluate_diff`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DiffFindings {
    /// Formatted outcome improvements from base to candidate.
    pub gains: Vec<String>,
    /// Formatted outcome regressions from base to candidate.
    pub losses: Vec<String>,
    /// Formatted objective/status flips detected between base and candidate.
    pub flips: Vec<String>,
    /// Formatted work-budget overrun warnings surfaced during diff evaluation.
    pub budget_overruns: Vec<String>,
    /// Descriptions of violated gate assertions, empty when passing.
    pub gate_failures: Vec<String>,
}

/// Summary of a paired ledger comparison.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct DiffSummary {
    /// Number of paired rows present in both ledgers.
    pub paired: usize,
    /// Aggregate outcome counts for the base ledger across paired rows.
    pub base_counts: SummaryCounts,
    /// Aggregate outcome counts for the candidate ledger across paired rows.
    pub cand_counts: SummaryCounts,
    /// Shifted geometric mean wall-clock ratio (`(cand + 10ms) / (base + 10ms)`) over paired rows.
    pub geomean_wall_ratio: f64,
    /// Timing and count breakdown over instances verified `exact` in both ledgers.
    pub common_exact: ExactComparison,
    /// Dual-bound win/loss tally over common bounded rows.
    pub dual_wl: WinLossComparison,
    /// Primal-objective win/loss tally over common incumbent rows.
    pub primal_wl: WinLossComparison,
    /// Relative gap comparison over rows with both objective and bound in both ledgers.
    pub gap: GapComparison,
    /// Dual-bound gap to published `opt:<val>` over paired bounded rows.
    pub published_dual_gap: DualGapComparison,
    /// Aggregate deterministic work, level-adjusted gap, and root phase-share telemetry.
    pub anytime: AnytimeComparison,
    /// Per-instance multi-permutation aggregation in sorted `(suite, instance)` order.
    pub permutation_summary: Vec<PermutationInstanceAggregate>,
    /// Per-instance gains, losses, flips, and gate violations.
    pub findings: DiffFindings,
}

/// Evaluates paired benchmark rows and optional regression gate checks.
pub fn evaluate_diff(
    base_rows: &[crate::BenchRow],
    cand_rows: &[crate::BenchRow],
    gate: Gate,
) -> Result<DiffSummary, crate::BenchError> {
    eval::evaluate_diff_impl(base_rows, cand_rows, gate, None)
}

/// Evaluates paired benchmark rows and optional regression gate checks against an explicit
/// deterministic work-unit `budget` (or `None` to use per-row `work_limit:`/`budget:` metadata).
pub fn evaluate_diff_with_budget(
    base_rows: &[crate::BenchRow],
    cand_rows: &[crate::BenchRow],
    gate: Gate,
    budget: Option<u64>,
) -> Result<DiffSummary, crate::BenchError> {
    eval::evaluate_diff_impl(base_rows, cand_rows, gate, budget)
}

/// Executes `milp-bench diff <base.tsv> <cand.tsv> [--gate-netlib|--gate-miplib|--gate-panel|--gate-low-budget|--gate-dev]`.
pub fn run_diff(args: crate::DiffArgs) -> Result<ExitCode, crate::BenchError> {
    if args.max_inc_drop.is_some() && !args.gate_miplib && !args.gate_panel && !args.gate_dev {
        return Err(crate::BenchError::InvalidArg(
            "--max-inc-drop requires --gate-miplib, --gate-panel, or --gate-dev".to_owned(),
        ));
    }
    if args.raw_work_limit == Some(0) {
        return Err(crate::BenchError::InvalidArg(
            "--raw-work-limit must be at least 1".to_owned(),
        ));
    }
    let explicit_budget = if let Some(raw) = args.raw_work_limit {
        Some(raw)
    } else {
        args.budget.map(|b| crate::work_unit_budget(b.max(1)))
    };

    let base_rows = read_tsv(&args.base)?;
    let cand_rows = read_tsv(&args.cand)?;
    let gate = if args.gate_netlib {
        Gate::Netlib
    } else if args.gate_miplib {
        match args.max_inc_drop {
            Some(n) if n > 0 => Gate::MiplibWithIncDrop { max_inc_drop: n },
            _ => Gate::Miplib,
        }
    } else if args.gate_panel {
        Gate::Panel {
            max_inc_drop: args.max_inc_drop.unwrap_or(1),
        }
    } else if args.gate_low_budget {
        Gate::LowBudget
    } else if args.gate_dev {
        Gate::Dev {
            max_inc_drop: args.max_inc_drop,
        }
    } else {
        Gate::None
    };
    let summary = evaluate_diff_with_budget(&base_rows, &cand_rows, gate, explicit_budget)?;

    report::print_diff_summary(&summary, base_rows.len(), cand_rows.len());

    if !summary.findings.gate_failures.is_empty() {
        for reason in &summary.findings.gate_failures {
            eprintln!("REGRESSION: {reason}");
        }
        return Ok(ExitCode::FAILURE);
    }

    Ok(ExitCode::SUCCESS)
}

pub(crate) fn compute_relative_gap_str(obj_str: &str, bnd_str: &str) -> Option<f64> {
    eval::compute_relative_gap_str(obj_str, bnd_str)
}

#[cfg(test)]
mod tests {
    use crate::diff;

    fn make_row(
        name: &str,
        status: &str,
        verdict: &str,
        obj: &str,
        bnd: &str,
        published: &str,
        gap_integral: Option<f64>,
    ) -> crate::BenchRow {
        crate::BenchRow {
            id: crate::BenchIdentity {
                suite: "miplib".to_owned(),
                instance: name.to_owned(),
                group: "mixed".to_owned(),
                rows: 50,
                cols: 100,
                nnz: None,
                max_col_nnz: None,
            },
            outcome: crate::BenchOutcome {
                status: status.to_owned(),
                verdict: verdict.to_owned(),
                objective: obj.to_owned(),
                bound: bnd.to_owned(),
                published: published.to_owned(),
                check: if obj == "-" { "none" } else { "met" }.to_owned(),
                detail: "-".to_owned(),
            },
            stats: crate::BenchStats {
                work: 10_000,
                nodes: 1,
                pivots: 100,
                wall_ms: 50,
            },
            anytime: crate::BenchAnytime {
                levels_done: usize::from(matches!(status, "optimal" | "infeasible" | "unbounded")),
                has_incumbent: obj != "-",
                root_heur_pct: Some(5.0),
                root_lp_pct: Some(20.0),
                rel_gap: None,
                incumbent_trail: crate::BenchIncumbentTrail::default(),
                gap_integral,
                primal_integral: None,
                tree_progress_final: None,
                tree_estimate_error: None,
            },
            phases: None,
        }
    }

    #[test]
    fn published_dual_gap_computes_means_and_shifted_geomean_for_opt_rows() {
        let base = vec![
            // opt:100, base bnd=80 => 20/100 = 0.20; cand bnd=90 => 10/100 = 0.10 (NO_INC!)
            make_row("no_inc_opt", "unknown", "open", "-", "80", "opt:100", None),
            // opt:0, denom=max(1,0)=1; base bnd=-0.4 => 0.40; cand bnd=-0.1 => 0.10
            make_row("zero_opt", "feasible", "open", "1", "-0.4", "opt:0", None),
            // best:100 must be excluded from published_dual_gap
            make_row("best_only", "unknown", "open", "-", "50", "best:100", None),
            // inf must be excluded
            make_row("inf_row", "unknown", "open", "-", "0", "inf", None),
        ];
        let cand = vec![
            make_row("no_inc_opt", "unknown", "open", "-", "90", "opt:100", None),
            make_row("zero_opt", "feasible", "open", "1", "-0.1", "opt:0", None),
            make_row("best_only", "unknown", "open", "-", "95", "best:100", None),
            make_row("inf_row", "unknown", "open", "-", "0", "inf", None),
        ];

        let summary = diff::evaluate_diff(&base, &cand, diff::Gate::None).unwrap();
        let dg = summary.published_dual_gap;
        assert_eq!(dg.common, 2);
        assert!((dg.mean_base_gap - 0.30).abs() < 1e-12);
        assert!((dg.mean_cand_gap - 0.10).abs() < 1e-12);
        let expected_geo = (((0.10_f64 + 0.01) / (0.20 + 0.01)).ln()
            + ((0.10_f64 + 0.01) / (0.40 + 0.01)).ln())
            / 2.0;
        assert!((dg.geomean_ratio - expected_geo.exp()).abs() < 1e-12);
    }

    #[test]
    fn dev_gate_enforces_hard_invariants_and_statistical_compensation() {
        let base = vec![
            make_row(
                "a#p0",
                "optimal",
                "pass",
                "100",
                "100",
                "opt:100",
                Some(0.05),
            ),
            make_row(
                "a#p1",
                "feasible",
                "open",
                "120",
                "80",
                "opt:100",
                Some(0.40),
            ),
            make_row(
                "b#p0",
                "feasible",
                "open",
                "120",
                "80",
                "opt:100",
                Some(0.40),
            ),
            make_row(
                "b#p1",
                "feasible",
                "open",
                "120",
                "80",
                "opt:100",
                Some(0.40),
            ),
        ];

        // 1. Multi-perm proven drop of 1 passes when gap_integral <= 0.99 AND geomean_gap_ratio <= 0.99.
        let cand_proven_comp = vec![
            make_row(
                "a#p0",
                "feasible",
                "open",
                "101",
                "99",
                "opt:100",
                Some(0.06),
            ),
            make_row(
                "a#p1",
                "feasible",
                "open",
                "105",
                "95",
                "opt:100",
                Some(0.20),
            ),
            make_row(
                "b#p0",
                "feasible",
                "open",
                "105",
                "95",
                "opt:100",
                Some(0.20),
            ),
            make_row(
                "b#p1",
                "feasible",
                "open",
                "105",
                "95",
                "opt:100",
                Some(0.20),
            ),
        ];
        let r1 = diff::evaluate_diff(
            &base,
            &cand_proven_comp,
            diff::Gate::Dev { max_inc_drop: None },
        )
        .unwrap();
        assert!(
            r1.findings.gate_failures.is_empty(),
            "{:?}",
            r1.findings.gate_failures
        );

        // 2. Single-perm proven drop of 1 MUST FAIL even with improved gaps.
        let base_single = vec![
            make_row("a", "optimal", "pass", "100", "100", "opt:100", Some(0.05)),
            make_row("b", "feasible", "open", "120", "80", "opt:100", Some(0.40)),
        ];
        let cand_single = vec![
            make_row("a", "feasible", "open", "101", "99", "opt:100", Some(0.06)),
            make_row("b", "feasible", "open", "105", "95", "opt:100", Some(0.15)),
        ];
        let r2 = diff::evaluate_diff(
            &base_single,
            &cand_single,
            diff::Gate::Dev { max_inc_drop: None },
        )
        .unwrap();
        assert!(!r2.findings.gate_failures.is_empty());

        // 3. Incumbent drop of 1 compensated by published_dual_gap < 0.98 passes.
        let cand_inc_dual_gap = vec![
            make_row(
                "a#p0",
                "optimal",
                "pass",
                "100",
                "100",
                "opt:100",
                Some(0.05),
            ),
            make_row("a#p1", "unknown", "open", "-", "95", "opt:100", Some(0.90)),
            make_row(
                "b#p0",
                "feasible",
                "open",
                "120",
                "90",
                "opt:100",
                Some(0.40),
            ),
            make_row(
                "b#p1",
                "feasible",
                "open",
                "120",
                "90",
                "opt:100",
                Some(0.40),
            ),
        ];
        let r3 = diff::evaluate_diff(
            &base,
            &cand_inc_dual_gap,
            diff::Gate::Dev { max_inc_drop: None },
        )
        .unwrap();
        assert!(r3.published_dual_gap.geomean_ratio < 0.98);
        assert!(
            r3.findings.gate_failures.is_empty(),
            "{:?}",
            r3.findings.gate_failures
        );

        // 4. Uncompensated incumbent drop of 1 fails.
        let cand_inc_uncomp = vec![
            make_row(
                "a#p0",
                "optimal",
                "pass",
                "100",
                "100",
                "opt:100",
                Some(0.05),
            ),
            make_row("a#p1", "unknown", "open", "-", "80", "opt:100", Some(0.90)),
            make_row(
                "b#p0",
                "feasible",
                "open",
                "120",
                "80",
                "opt:100",
                Some(0.40),
            ),
            make_row(
                "b#p1",
                "feasible",
                "open",
                "120",
                "80",
                "opt:100",
                Some(0.40),
            ),
        ];
        let r4 = diff::evaluate_diff(
            &base,
            &cand_inc_uncomp,
            diff::Gate::Dev { max_inc_drop: None },
        )
        .unwrap();
        assert!(!r4.findings.gate_failures.is_empty());

        // 5. Incumbent drop exceeding allowed_inc_drop fails even if compensated.
        let cand_inc_drop2 = vec![
            make_row(
                "a#p0",
                "optimal",
                "pass",
                "100",
                "100",
                "opt:100",
                Some(0.05),
            ),
            make_row("a#p1", "unknown", "open", "-", "98", "opt:100", Some(0.30)),
            make_row("b#p0", "unknown", "open", "-", "98", "opt:100", Some(0.30)),
            make_row(
                "b#p1",
                "optimal",
                "pass",
                "100",
                "100",
                "opt:100",
                Some(0.05),
            ),
        ];
        let r5 = diff::evaluate_diff(
            &base,
            &cand_inc_drop2,
            diff::Gate::Dev { max_inc_drop: None },
        )
        .unwrap();
        assert!(!r5.findings.gate_failures.is_empty());
        let r5_override = diff::evaluate_diff(
            &base,
            &cand_inc_drop2,
            diff::Gate::Dev {
                max_inc_drop: Some(2),
            },
        )
        .unwrap();
        assert!(
            r5_override.findings.gate_failures.is_empty(),
            "{:?}",
            r5_override.findings.gate_failures
        );

        // 6. Both gap_integral > 1.015 AND geomean_gap_ratio > 1.015 fails; only one passes.
        let cand_both_regress = vec![
            make_row(
                "a#p0",
                "optimal",
                "pass",
                "100",
                "100",
                "opt:100",
                Some(0.05),
            ),
            make_row(
                "a#p1",
                "feasible",
                "open",
                "130",
                "70",
                "opt:100",
                Some(0.55),
            ),
            make_row(
                "b#p0",
                "feasible",
                "open",
                "130",
                "70",
                "opt:100",
                Some(0.55),
            ),
            make_row(
                "b#p1",
                "feasible",
                "open",
                "130",
                "70",
                "opt:100",
                Some(0.55),
            ),
        ];
        let r6 = diff::evaluate_diff(
            &base,
            &cand_both_regress,
            diff::Gate::Dev { max_inc_drop: None },
        )
        .unwrap();
        assert!(!r6.findings.gate_failures.is_empty());

        let cand_one_regress = vec![
            make_row(
                "a#p0",
                "optimal",
                "pass",
                "100",
                "100",
                "opt:100",
                Some(0.05),
            ),
            make_row(
                "a#p1",
                "feasible",
                "open",
                "120",
                "80",
                "opt:100",
                Some(0.45),
            ),
            make_row(
                "b#p0",
                "feasible",
                "open",
                "120",
                "80",
                "opt:100",
                Some(0.45),
            ),
            make_row(
                "b#p1",
                "feasible",
                "open",
                "120",
                "80",
                "opt:100",
                Some(0.45),
            ),
        ];
        let r7 = diff::evaluate_diff(
            &base,
            &cand_one_regress,
            diff::Gate::Dev { max_inc_drop: None },
        )
        .unwrap();
        assert!(
            r7.findings.gate_failures.is_empty(),
            "{:?}",
            r7.findings.gate_failures
        );

        // 7. Hard fail on wrong > 0 and bnd drop.
        let cand_wrong = vec![
            make_row(
                "a#p0",
                "optimal",
                "wrong",
                "100",
                "100",
                "opt:100",
                Some(0.05),
            ),
            make_row(
                "a#p1",
                "feasible",
                "open",
                "120",
                "80",
                "opt:100",
                Some(0.40),
            ),
            make_row(
                "b#p0",
                "feasible",
                "open",
                "120",
                "80",
                "opt:100",
                Some(0.40),
            ),
            make_row(
                "b#p1",
                "feasible",
                "open",
                "120",
                "80",
                "opt:100",
                Some(0.40),
            ),
        ];
        assert!(
            !diff::evaluate_diff(&base, &cand_wrong, diff::Gate::Dev { max_inc_drop: None })
                .unwrap()
                .findings
                .gate_failures
                .is_empty()
        );
        let cand_bnd_drop = vec![
            make_row(
                "a#p0",
                "optimal",
                "pass",
                "100",
                "100",
                "opt:100",
                Some(0.05),
            ),
            make_row(
                "a#p1",
                "feasible",
                "open",
                "120",
                "-",
                "opt:100",
                Some(0.40),
            ),
            make_row(
                "b#p0",
                "feasible",
                "open",
                "120",
                "80",
                "opt:100",
                Some(0.40),
            ),
            make_row(
                "b#p1",
                "feasible",
                "open",
                "120",
                "80",
                "opt:100",
                Some(0.40),
            ),
        ];
        assert!(
            !diff::evaluate_diff(
                &base,
                &cand_bnd_drop,
                diff::Gate::Dev { max_inc_drop: None },
            )
            .unwrap()
            .findings
            .gate_failures
            .is_empty()
        );
    }
}
