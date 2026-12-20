//! Per-instance 12-phase deterministic work-share ledger serialization for `--phases-out`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use serde::Serialize;

/// Canonical 12 solver search-phase column stems for `--phases-out`.
pub const PHASE_NAMES: [&str; 12] = [
    "presolve",
    "root_lp",
    "root_cuts",
    "root_heuristics",
    "node_lp",
    "strong_branching",
    "tree_cuts",
    "propagation_conflict",
    "tree_heuristics",
    "sub_mip",
    "restart_lex_handoff",
    "node_overhead",
];

/// Per-instance phase breakdown row serialized by `--phases-out` (`.tsv` or `.json`).
#[derive(Clone, Debug, Serialize)]
pub struct PhaseRow {
    /// Suite identifier.
    pub suite: String,
    /// Instance identifier (including optional `#p<k>` suffix).
    pub instance: String,
    /// Group/panel/family identifier.
    pub group: String,
    /// Terminal solver status string.
    pub status: String,
    /// Exact benchmark verdict string.
    pub verdict: String,
    /// Total deterministic work units spent.
    pub work: u64,
    /// Branch-and-bound nodes explored.
    pub nodes: u64,
    /// Elapsed wall-clock duration in milliseconds.
    pub wall_ms: u128,
    /// Deterministic work attributed to heuristic LPs.
    pub heur_lp_raw: u64,
    /// Deterministic work attributed to root and tree relaxation LPs.
    pub relax_lp_raw: u64,
    /// Remaining deterministic work units.
    pub other_raw: u64,
    /// Per-phase work share percentage (`0.0..=100.0`).
    pub phase_pct: BTreeMap<&'static str, f64>,
    /// Per-phase raw deterministic work units.
    pub phase_raw: BTreeMap<&'static str, u64>,
}

impl PhaseRow {
    /// Builds a [`PhaseRow`] from a completed [`crate::BenchRow`].
    #[must_use]
    pub fn from_row(row: &crate::BenchRow) -> Self {
        let mut phase_pct = BTreeMap::new();
        let mut phase_raw = BTreeMap::new();
        let (heur_lp_raw, relax_lp_raw, phase_sum) = match row.phases {
            Some(ref p) => {
                let sum: u64 = p.phases.iter().copied().fold(0_u64, u64::saturating_add);
                let denom = row.stats.work.max(sum);
                for (name, &raw) in PHASE_NAMES.iter().zip(p.phases.iter()) {
                    phase_raw.insert(*name, raw);
                    let pct = if denom == 0 {
                        0.0
                    } else {
                        (100.0 * (raw as f64) / (denom as f64)).clamp(0.0, 100.0)
                    };
                    phase_pct.insert(*name, pct);
                }
                (p.heur_lp_raw, p.node_lp_raw, sum)
            }
            None => {
                for name in PHASE_NAMES {
                    phase_raw.insert(name, 0);
                    phase_pct.insert(name, 0.0);
                }
                (0, 0, 0)
            }
        };

        Self {
            suite: row.id.suite.clone(),
            instance: row.id.instance.clone(),
            group: row.id.group.clone(),
            status: row.outcome.status.clone(),
            verdict: row.outcome.verdict.clone(),
            work: row.stats.work,
            nodes: row.stats.nodes,
            wall_ms: row.stats.wall_ms,
            heur_lp_raw,
            relax_lp_raw,
            other_raw: row.stats.work.saturating_sub(phase_sum),
            phase_pct,
            phase_raw,
        }
    }
}

/// Returns the 35-column TSV header string for `--phases-out`.
#[must_use]
pub fn phases_tsv_header() -> String {
    let mut out = String::from(
        "suite\tinstance\tgroup\tstatus\tverdict\twork\tnodes\twall_ms\theur_lp_raw\trelax_lp_raw\tother_raw",
    );
    for name in PHASE_NAMES {
        let _ = write!(&mut out, "\t{name}_pct");
    }
    for name in PHASE_NAMES {
        let _ = write!(&mut out, "\t{name}_raw");
    }

    out
}

/// Formats `rows` into a complete `--phases-out` TSV string (header + one line per row).
#[must_use]
pub fn format_phases_tsv(rows: &[PhaseRow]) -> String {
    let mut out = phases_tsv_header();
    out.push('\n');
    for row in rows {
        let _ = write!(
            &mut out,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            row.suite,
            row.instance,
            row.group,
            row.status,
            row.verdict,
            row.work,
            row.nodes,
            row.wall_ms,
            row.heur_lp_raw,
            row.relax_lp_raw,
            row.other_raw
        );
        for name in PHASE_NAMES {
            let pct = row.phase_pct.get(name).copied().unwrap_or(0.0);
            let _ = write!(&mut out, "\t{pct:.2}");
        }
        for name in PHASE_NAMES {
            let raw = row.phase_raw.get(name).copied().unwrap_or(0);
            let _ = write!(&mut out, "\t{raw}");
        }
        out.push('\n');
    }

    out
}

pub(super) fn write_phases_output(
    phases_path: &Path,
    rows: &[PhaseRow],
) -> Result<(), crate::BenchError> {
    if phases_path.extension().and_then(|e| e.to_str()) == Some("json") {
        let json = serde_json::to_string_pretty(rows)
            .map_err(|e| crate::BenchError::Ledger(e.to_string()))?;
        fs::write(phases_path, format!("{json}\n")).map_err(|source| crate::BenchError::Io {
            path: phases_path.display().to_string(),
            source,
        })?;
    } else {
        let tsv = format_phases_tsv(rows);
        fs::write(phases_path, tsv).map_err(|source| crate::BenchError::Io {
            path: phases_path.display().to_string(),
            source,
        })?;
    }

    Ok(())
}
