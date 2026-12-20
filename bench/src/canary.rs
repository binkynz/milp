//! Curated Tier-1 canary suite (`--suite canary`) spanning fast multilevel OR models,
//! MIPLIB 2017 benchmarks (when `--data` is provided), and representative Netlib LPs (when
//! `--netlib-data` is provided).

use std::collections::BTreeSet;
use std::num::NonZeroU64;
use std::path::Path;
use std::time::Duration;

use milp::options;

use crate::{manifest, miplib, multilevel, netlib, runner};

/// Execution parameters for [`run_canary`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct CanaryRequest<'a> {
    /// Optional MIPLIB `.mps.gz` fixture directory (`--data`).
    pub data: Option<&'a Path>,
    /// Optional Netlib LP fixture directory (`--netlib-data`).
    pub netlib_data: Option<&'a Path>,
    /// Optional `--only` CSV filter.
    pub only: Option<&'a str>,
    /// Deterministic work-unit cap per MILP/multilevel instance.
    pub work_limit: u64,
    /// Calibrated budget multiplier.
    pub budget_multiple: u32,
    /// Optional explicit `--raw-work-limit`.
    pub raw_work_limit: Option<u64>,
    /// Optional branch-and-bound node limit overriding work-unit budgets (`1` = root only).
    pub node_limit: Option<NonZeroU64>,
    /// Outer parallel worker count (`>= 1`).
    pub workers: usize,
    /// Per-instance solver threads (`>= 1`).
    pub threads: u16,
    /// Netlib scaling mode.
    pub scale: crate::ScaleMode,
    /// Netlib simplex algorithm selector.
    pub method: crate::MethodMode,
    /// Base solver options (with any `--settings` applied).
    pub options: options::Options,
    /// Optional wall-clock timeout per instance.
    pub timeout: Option<Duration>,
    /// Number of permutations per instance (`>= 1`).
    pub permutations: u32,
    /// Optional per-component deterministic ablation overrides.
    pub ablation: Option<&'a milp_model::ablation::AblationOverrides>,
}

#[derive(Clone)]
enum CanaryTarget {
    Netlib(manifest::NetlibEntry),
    Miplib(manifest::MiplibEntry),
    Multilevel(multilevel::MultilevelInstance),
}

impl CanaryTarget {
    fn name(&self) -> &str {
        match self {
            Self::Netlib(e) => &e.name,
            Self::Miplib(e) => &e.name,
            Self::Multilevel(i) => &i.name,
        }
    }
}

/// Runs the deterministic curated canary suite across enabled sub-suites.
pub fn run_canary(req: &CanaryRequest<'_>) -> Result<Vec<crate::BenchRow>, crate::BenchError> {
    let items = select_canary_items(req.data, req.netlib_data, req.only)?;
    if items.is_empty() {
        return Err(crate::BenchError::InvalidArg(
            "no canary instances matched the filter".to_owned(),
        ));
    }

    let perms = req.permutations.max(1);
    let tasks: Vec<(&CanaryTarget, u32)> = items
        .iter()
        .flat_map(|item| (0..perms).map(move |perm_idx| (item, perm_idx)))
        .collect();

    let rows = runner::run_parallel(&tasks, req.workers, |(item, perm_idx)| {
        let perm = if perms == 1 { None } else { Some(*perm_idx) };
        let mut row = execute_canary_item(item, req, perm);
        row.id.suite = "canary".to_owned();
        if perms > 1 {
            row.id.instance = format!("{}#p{perm_idx}", item.name());
        }
        row
    });

    Ok(rows)
}

fn select_canary_items(
    miplib_dir: Option<&Path>,
    netlib_dir: Option<&Path>,
    only: Option<&str>,
) -> Result<Vec<CanaryTarget>, crate::BenchError> {
    let filter = runner::parse_filter(only);
    let mut items = Vec::new();

    if let Some(dir) = netlib_dir {
        if !dir.exists() {
            return Err(crate::BenchError::InvalidArg(format!(
                "--netlib-data directory '{}' does not exist",
                dir.display()
            )));
        }
        let manifest_path = crate::resolve_manifest_path(crate::SuiteKind::Netlib, None)?;
        let entries = manifest::load_netlib(&manifest_path)?;
        let allowed: BTreeSet<&str> = manifest::NETLIB_CANARY.iter().copied().collect();
        for entry in entries {
            if !allowed.contains(entry.name.as_str()) {
                continue;
            }
            if let Some(f) = &filter
                && !f.contains(&entry.name)
                && !f.contains(&entry.group)
                && !f.contains("netlib")
            {
                continue;
            }
            items.push(CanaryTarget::Netlib(entry));
        }
    }

    if let Some(dir) = miplib_dir {
        if !dir.exists() {
            return Err(crate::BenchError::InvalidArg(format!(
                "--data directory '{}' does not exist",
                dir.display()
            )));
        }
        let manifest_path = crate::resolve_manifest_path(crate::SuiteKind::Miplib, None)?;
        let entries = manifest::load_miplib(&manifest_path)?;
        let allowed: BTreeSet<&str> = manifest::MIPLIB_CANARY.iter().copied().collect();
        let miplib_filter = runner::parse_miplib_filter(only);
        for entry in entries {
            if !allowed.contains(entry.name.as_str()) {
                continue;
            }
            if let Some(f) = &miplib_filter
                && !runner::miplib_entry_matches(&entry, Some(f))
                && !f.contains("miplib")
            {
                continue;
            }
            items.push(CanaryTarget::Miplib(entry));
        }
    }

    let allowed_ml: BTreeSet<&str> = manifest::MULTILEVEL_CANARY.iter().copied().collect();
    for inst in multilevel::generate_suite() {
        if !allowed_ml.contains(inst.name.as_str()) {
            continue;
        }
        if let Some(f) = &filter
            && !f.contains(&inst.name)
            && !f.contains(inst.family)
            && !f.contains("multilevel")
        {
            continue;
        }
        items.push(CanaryTarget::Multilevel(inst));
    }

    Ok(items)
}

fn execute_canary_item(
    item: &CanaryTarget,
    req: &CanaryRequest<'_>,
    permutation: Option<u32>,
) -> crate::BenchRow {
    match item {
        CanaryTarget::Netlib(entry) => {
            let dir = req.netlib_data.unwrap_or_else(|| Path::new("."));
            netlib::run_instance(
                entry,
                dir,
                (req.scale, req.method),
                req.timeout,
                permutation,
            )
        }
        CanaryTarget::Miplib(entry) => {
            let dir = req.data.unwrap_or_else(|| Path::new("."));
            let mreq = miplib::MiplibRunRequest {
                data_dir: dir,
                budget_multiple: req.budget_multiple,
                raw_work_limit: req.raw_work_limit,
                node_limit: req.node_limit,
                threads: req.threads,
                options: req.options.clone(),
                timeout: req.timeout,
                permutation,
                ablation: req.ablation,
            };
            miplib::run_instance(entry, &mreq)
        }
        CanaryTarget::Multilevel(inst) => {
            let mreq = multilevel::MultilevelRunRequest {
                work_limit: req.work_limit,
                node_limit: req.node_limit,
                threads: req.threads,
                options: req.options.clone(),
                timeout: req.timeout,
                permutation,
                ablation: req.ablation.cloned(),
            };
            multilevel::run_instance(inst, &mreq)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use crate::{canary, manifest, multilevel};

    #[test]
    fn canary_lists_contain_exact_unique_targets_from_manifests_and_suite() {
        assert_eq!(manifest::NETLIB_CANARY.len(), 10);
        assert_eq!(manifest::MIPLIB_CANARY.len(), 10);
        assert_eq!(manifest::MULTILEVEL_CANARY.len(), 5);

        let netlib_path = crate::resolve_manifest_path(crate::SuiteKind::Netlib, None).unwrap();
        let netlib_names: BTreeSet<String> = manifest::load_netlib(&netlib_path)
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        for name in manifest::NETLIB_CANARY {
            assert!(netlib_names.contains(*name), "missing Netlib canary {name}");
        }

        let miplib_path = crate::resolve_manifest_path(crate::SuiteKind::Miplib, None).unwrap();
        let miplib_names: BTreeSet<String> = manifest::load_miplib(&miplib_path)
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        for name in manifest::MIPLIB_CANARY {
            assert!(miplib_names.contains(*name), "missing MIPLIB canary {name}");
        }

        let ml_names: BTreeSet<String> = multilevel::generate_suite()
            .into_iter()
            .map(|i| i.name)
            .collect();
        for name in manifest::MULTILEVEL_CANARY {
            assert!(ml_names.contains(*name), "missing Multilevel canary {name}");
        }
    }

    #[test]
    fn select_canary_items_handles_optional_dirs_gracefully() {
        let ml_only = canary::select_canary_items(None, None, None).unwrap();
        assert_eq!(ml_only.len(), 5);

        let filtered = canary::select_canary_items(None, None, Some("sbs_01_pack_2l")).unwrap();
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered.first().unwrap().name(), "sbs_01_pack_2l");
    }
}
