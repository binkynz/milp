#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Deterministic fuzz corpus replay and `SplitMix64` byte-stream coverage across all 8 libFuzzer
//! harnesses without requiring `cargo-fuzz`.

use std::fs;
use std::path::PathBuf;

use milp::options;

#[path = "support/generator.rs"]
mod generator;
#[path = "support/oracle.rs"]
mod oracle;
mod support;

type HarnessFn = fn(&[u8]) -> Result<(), generator::FuzzFailure>;

#[test]
fn replays_existing_and_v3_fuzz_corpora_across_all_8_targets() {
    let harnesses: [(&str, HarnessFn); 8] = [
        ("mps_parse", generator::check_mps_parse),
        ("lp_exact", generator::check_lp_exact),
        ("milp_exact", generator::check_milp_exact),
        ("cut_validity", generator::check_cut_validity),
        ("vipr_verify", generator::check_vipr_verify),
        ("presolve_replay", generator::check_presolve_replay),
        (
            "parallel_determinism",
            generator::check_parallel_determinism,
        ),
        ("anytime_contract", generator::check_anytime_contract),
    ];

    let mut disk_replayed = 0_usize;
    let mut failures = Vec::new();
    for (dir_name, harness) in harnesses {
        let dir = support::corpus_dir(dir_name);
        if dir.is_dir() {
            let files: Vec<PathBuf> = support::sorted_corpus_files(dir_name);
            for path in &files {
                let bytes = fs::read(path)
                    .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
                if let Err(e) = harness(&bytes) {
                    failures.push(format!("{dir_name}/{}: {e}", path.display()));
                }
                disk_replayed = disk_replayed.saturating_add(1);
            }
        }

        // Empty and tiny malformed inputs must exit gracefully as uninteresting, never fail.
        harness(&[]).expect("empty slice should not fail");
        harness(&[0_u8, 1, 2, 3]).expect("short slice should not fail");
    }
    assert!(
        failures.is_empty(),
        "corpus failures ({}):\n{}",
        failures.len(),
        failures.join("\n")
    );

    // Encode and replay curated v3 seeds through all MILP/v3 fuzz harnesses directly.
    for (name, fuzz_spec) in &generator::curated_v3_milp_seeds() {
        let encoded = fuzz_spec.encode();
        generator::check_milp_exact(&encoded)
            .unwrap_or_else(|e| panic!("curated {name} milp_exact failed: {e}"));
        generator::check_cut_validity(&encoded)
            .unwrap_or_else(|e| panic!("curated {name} cut_validity failed: {e}"));
        generator::check_vipr_verify(&encoded)
            .unwrap_or_else(|e| panic!("curated {name} vipr_verify failed: {e}"));
        generator::check_presolve_replay(&encoded)
            .unwrap_or_else(|e| panic!("curated {name} presolve_replay failed: {e}"));
        generator::check_parallel_determinism(&encoded)
            .unwrap_or_else(|e| panic!("curated {name} parallel_determinism failed: {e}"));
        generator::check_anytime_contract(&encoded)
            .unwrap_or_else(|e| panic!("curated {name} anytime_contract failed: {e}"));

        let built = fuzz_spec
            .to_small_milp(name, false)
            .to_built_model()
            .unwrap();
        let out = built.solve(&options::Options::default()).unwrap();
        support::assert_outcome_valid(&format!("corpus_curated_{name}"), &built, &out);
    }

    // Deterministic SplitMix64 byte streams across all 8 harnesses
    let mut rng = support::SplitMix64::new(0xF022_C029_0000_0008);
    for (name, harness) in harnesses {
        for len in [16_usize, 48, 96, 160] {
            let mut buf = Vec::with_capacity(len);
            for _ in 0..len {
                buf.push((rng.next_u64() & 0xFF) as u8);
            }
            harness(&buf)
                .unwrap_or_else(|e| panic!("SplitMix64 stream failed {name} (len={len}): {e}"));
        }
    }

    assert!(
        disk_replayed >= 1 || !support::corpus_dir("lp_exact").exists(),
        "expected corpus files under fuzz/corpus when present"
    );
}
