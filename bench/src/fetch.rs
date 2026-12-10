//! Benchmark cache fetching, SHA-256 verification, and EMPS decompression for
//! `milp-bench fetch`.

use std::fs;
use std::io::Read as _;
use std::io::Write as _;
use std::path::Path;
use std::process::{Command, ExitCode};

use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;

use crate::{manifest, runner};

/// Executes `milp-bench fetch`.
pub fn run_fetch(args: crate::FetchArgs) -> Result<ExitCode, crate::BenchError> {
    let cache_root = crate::resolve_cache_dir(args.cache.as_deref())?;

    match args.suite {
        crate::SuiteKind::Netlib => {
            let manifest_path = crate::resolve_manifest_path(args.suite, args.manifest.as_deref())?;
            fetch_netlib(&cache_root, &manifest_path, args.only.as_deref(), None)?;
            Ok(ExitCode::SUCCESS)
        }
        crate::SuiteKind::Miplib => {
            let manifest_path = crate::resolve_manifest_path(args.suite, args.manifest.as_deref())?;
            fetch_miplib(&cache_root, &manifest_path, args.only.as_deref(), None)?;
            Ok(ExitCode::SUCCESS)
        }
        crate::SuiteKind::Canary => {
            if args.manifest.is_some() {
                return Err(crate::BenchError::InvalidArg(
                    "--manifest is not supported with --suite canary".to_owned(),
                ));
            }
            let netlib_manifest = crate::resolve_manifest_path(crate::SuiteKind::Netlib, None)?;
            let miplib_manifest = crate::resolve_manifest_path(crate::SuiteKind::Miplib, None)?;
            fetch_netlib(
                &cache_root,
                &netlib_manifest,
                args.only.as_deref(),
                Some(manifest::NETLIB_CANARY),
            )?;
            fetch_miplib(
                &cache_root,
                &miplib_manifest,
                args.only.as_deref(),
                Some(manifest::MIPLIB_CANARY),
            )?;
            Ok(ExitCode::SUCCESS)
        }
        crate::SuiteKind::Multilevel => Err(crate::BenchError::InvalidArg(
            "suite 'multilevel' is generated in-memory and does not require fetching".to_owned(),
        )),
    }
}

fn fetch_netlib(
    cache_root: &Path,
    manifest_path: &Path,
    only: Option<&str>,
    subset: Option<&[&str]>,
) -> Result<(), crate::BenchError> {
    let filter = runner::parse_filter(only);
    let entries = manifest::load_netlib(manifest_path)?;
    let dest_dir = cache_root.join("netlib");
    fs::create_dir_all(&dest_dir).map_err(|source| crate::BenchError::Io {
        path: dest_dir.display().to_string(),
        source,
    })?;
    let selected: Vec<&manifest::NetlibEntry> = entries
        .iter()
        .filter(|e| subset.is_none_or(|names| names.contains(&e.name.as_str())))
        .filter(|e| {
            filter
                .as_ref()
                .is_none_or(|f| f.contains(&e.name) || f.contains(&e.group))
        })
        .collect();
    let (mut skipped, mut fetched) = (0_usize, 0_usize);
    for entry in selected {
        if entry.load_mps_text(&dest_dir).is_ok() {
            skipped += 1;
            continue;
        }
        fetch_netlib_entry(entry, &dest_dir)?;
        fetched += 1;
        eprintln!("fetched netlib/{} (SHA-256 verified)", entry.name);
    }
    println!(
        "fetch netlib: fetched={fetched} cached={skipped} dir={}",
        dest_dir.display()
    );
    Ok(())
}

fn fetch_miplib(
    cache_root: &Path,
    manifest_path: &Path,
    only: Option<&str>,
    subset: Option<&[&str]>,
) -> Result<(), crate::BenchError> {
    let filter = runner::parse_miplib_filter(only);
    let entries = manifest::load_miplib(manifest_path)?;
    let dest_dir = cache_root.join("miplib");
    fs::create_dir_all(&dest_dir).map_err(|source| crate::BenchError::Io {
        path: dest_dir.display().to_string(),
        source,
    })?;
    let selected: Vec<&manifest::MiplibEntry> = entries
        .iter()
        .filter(|e| subset.is_none_or(|names| names.contains(&e.name.as_str())))
        .filter(|e| runner::miplib_entry_matches(e, filter.as_ref()))
        .collect();
    let (mut skipped, mut fetched) = (0_usize, 0_usize);
    for entry in selected {
        if entry.verified_path(&dest_dir).is_ok() {
            skipped += 1;
            continue;
        }
        fetch_miplib_entry(entry, &dest_dir)?;
        fetched += 1;
        eprintln!("fetched miplib/{} (SHA-256 verified)", entry.name);
    }
    println!(
        "fetch miplib: fetched={fetched} cached={skipped} dir={}",
        dest_dir.display()
    );
    Ok(())
}

fn curl_download(url: &str, dest: &Path) -> Result<(), crate::BenchError> {
    let status = Command::new("curl")
        .arg("-fsSL")
        .arg("--retry")
        .arg("3")
        .arg("-A")
        .arg("milp-bench/0.1")
        .arg("-o")
        .arg(dest)
        .arg(url)
        .status()
        .map_err(|e| crate::BenchError::Download(format!("spawning curl for {url}: {e}")))?;
    if !status.success() {
        let _ = fs::remove_file(dest);
        return Err(crate::BenchError::Download(format!(
            "curl failed for {url} with status {status}"
        )));
    }

    Ok(())
}

fn fetch_netlib_entry(
    entry: &manifest::NetlibEntry,
    dest_dir: &Path,
) -> Result<(), crate::BenchError> {
    let tmp_raw = dest_dir.join(format!(".{}.raw.tmp", entry.name));
    curl_download(&entry.url, &tmp_raw)?;
    let raw_bytes = fs::read(&tmp_raw).map_err(|source| crate::BenchError::Io {
        path: tmp_raw.display().to_string(),
        source,
    })?;
    let _ = fs::remove_file(&tmp_raw);

    let got_fetched = manifest::sha256_hex(&raw_bytes);
    if got_fetched != entry.sha256_fetched {
        return Err(crate::BenchError::Download(format!(
            "{}: downloaded SHA-256 {got_fetched} != manifest {}",
            entry.name, entry.sha256_fetched
        )));
    }

    let compressed = if entry.url.ends_with(".gz") {
        let mut s = String::new();
        GzDecoder::new(raw_bytes.as_slice())
            .read_to_string(&mut s)
            .map_err(|e| {
                crate::BenchError::Download(format!(
                    "{}: decompressing fetched archive: {e}",
                    entry.name
                ))
            })?;
        s
    } else {
        String::from_utf8(raw_bytes).map_err(|e| {
            crate::BenchError::Download(format!(
                "{}: fetched file is not UTF-8/ASCII: {e}",
                entry.name
            ))
        })?
    };

    let mps_text = manifest::emps::expand(&compressed).map_err(|e| {
        crate::BenchError::Download(format!("{}: expanding Netlib format: {e}", entry.name))
    })?;
    let got_mps = manifest::sha256_hex(mps_text.as_bytes());
    if got_mps != entry.sha256_mps {
        return Err(crate::BenchError::Download(format!(
            "{}: expanded MPS SHA-256 {got_mps} != manifest {}",
            entry.name, entry.sha256_mps
        )));
    }

    let tmp_gz = dest_dir.join(format!(".{}.mps.gz.tmp", entry.name));
    let final_gz = dest_dir.join(format!("{}.mps.gz", entry.name));
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(mps_text.as_bytes())
        .map_err(|source| crate::BenchError::Io {
            path: tmp_gz.display().to_string(),
            source,
        })?;
    let gz_bytes = enc.finish().map_err(|source| crate::BenchError::Io {
        path: tmp_gz.display().to_string(),
        source,
    })?;
    fs::write(&tmp_gz, gz_bytes).map_err(|source| crate::BenchError::Io {
        path: tmp_gz.display().to_string(),
        source,
    })?;
    fs::rename(&tmp_gz, &final_gz).map_err(|source| crate::BenchError::Io {
        path: final_gz.display().to_string(),
        source,
    })?;

    Ok(())
}

fn fetch_miplib_entry(
    entry: &manifest::MiplibEntry,
    dest_dir: &Path,
) -> Result<(), crate::BenchError> {
    let url = entry.upstream_url();
    let tmp = dest_dir.join(format!(".{}.mps.gz.tmp", entry.name));
    let final_path = dest_dir.join(format!("{}.mps.gz", entry.name));
    curl_download(&url, &tmp)?;
    let bytes = fs::read(&tmp).map_err(|source| crate::BenchError::Io {
        path: tmp.display().to_string(),
        source,
    })?;
    let got = manifest::sha256_hex(&bytes);
    if got != entry.sha256 {
        let _ = fs::remove_file(&tmp);
        return Err(crate::BenchError::Download(format!(
            "{}: downloaded SHA-256 {got} != manifest {}",
            entry.name, entry.sha256
        )));
    }
    fs::rename(&tmp, &final_path).map_err(|source| crate::BenchError::Io {
        path: final_path.display().to_string(),
        source,
    })?;

    Ok(())
}
