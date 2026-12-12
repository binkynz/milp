#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Compile-fail UI tests verifying type-level and encapsulation guarantees of the public `milp` API.
//!
//! To refresh normalized `.stderr` snapshots after an intentional diagnostic update:
//! `UPDATE_UI_STDERR=1 cargo test -p milp --test compile_fail`

use std::env;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::SystemTime;

#[test]
fn public_api_compile_fail_guarantees() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let ui_dir = manifest_dir.join("tests").join("ui");
    assert!(
        ui_dir.is_dir(),
        "missing UI directory: {}",
        ui_dir.display()
    );

    let rustc = env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let deps_dir = locate_deps_dir();
    let milp_rlib = locate_matching_milp_rlib(&rustc, &deps_dir);

    let mut cases = collect_ui_cases(&ui_dir);
    assert!(
        !cases.is_empty(),
        "expected at least one UI test under {}",
        ui_dir.display()
    );
    cases.sort();

    let overwrite = env::var_os("UPDATE_UI_STDERR").is_some();
    let out_dir = env::temp_dir().join(format!("milp_compile_fail_{}", std::process::id()));
    fs::create_dir_all(&out_dir).expect("create temporary compile-fail directory");

    for (idx, rs_path) in cases.iter().enumerate() {
        let stem = rs_path
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("UTF-8 UI filename");
        let rmeta_path = out_dir.join(format!("ui_{idx}_{stem}.rmeta"));
        let output = Command::new(&rustc)
            .arg("--edition")
            .arg("2024")
            .arg("--crate-type")
            .arg("lib")
            .arg("--emit=metadata")
            .arg("--color=never")
            .arg("-o")
            .arg(&rmeta_path)
            .arg("-L")
            .arg(format!("dependency={}", deps_dir.display()))
            .arg("--extern")
            .arg(format!("milp={}", milp_rlib.display()))
            .arg(rs_path)
            .output()
            .expect("invoke rustc on UI compile-fail case");

        assert!(
            !output.status.success(),
            "UI case {} unexpectedly compiled cleanly!",
            rs_path.display()
        );

        let raw_stderr = String::from_utf8_lossy(&output.stderr);
        let normalized = normalize_stderr(&raw_stderr, &ui_dir, manifest_dir.as_path());
        let stderr_path = rs_path.with_extension("stderr");

        if overwrite {
            fs::write(&stderr_path, normalized.as_bytes()).expect("write .stderr baseline");
        } else {
            let expected = fs::read_to_string(&stderr_path).unwrap_or_else(|err| {
                panic!(
                    "missing baseline {} ({err}); re-run with UPDATE_UI_STDERR=1",
                    stderr_path.display()
                )
            });
            assert_stderr_matches(rs_path, &expected, &normalized);
        }
    }

    let _ = fs::remove_dir_all(&out_dir);
}

fn collect_ui_cases(ui_dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let entries = fs::read_dir(ui_dir).expect("read tests/ui directory");
    for entry in entries {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
            out.push(path);
        }
    }
    out
}

fn locate_deps_dir() -> PathBuf {
    let exe = env::current_exe().expect("current_exe");
    let exe_dir = exe.parent().expect("test executable parent dir");
    if has_milp_rlib(exe_dir) {
        return exe_dir.to_path_buf();
    }
    let fallback = exe_dir.join("deps");
    if has_milp_rlib(&fallback) {
        return fallback;
    }
    panic!(
        "could not locate deps directory containing libmilp-*.rlib near {}",
        exe.display()
    );
}

fn has_milp_rlib(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| is_milp_rlib(&entry.path()))
}

fn is_milp_rlib(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    (name == "libmilp.rlib" || name.starts_with("libmilp-"))
        && path.extension().and_then(|e| e.to_str()) == Some("rlib")
}

fn locate_matching_milp_rlib(rustc: &std::ffi::OsStr, deps_dir: &Path) -> PathBuf {
    let mut candidates: Vec<(SystemTime, PathBuf)> = fs::read_dir(deps_dir)
        .expect("read deps dir")
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| is_milp_rlib(path))
        .map(|path| {
            let modified = fs::metadata(&path)
                .and_then(|meta| meta.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            (modified, path)
        })
        .collect();

    candidates.sort_by(|(ta, pa), (tb, pb)| tb.cmp(ta).then_with(|| pa.cmp(pb)));
    assert!(
        !candidates.is_empty(),
        "no libmilp-*.rlib found in {}",
        deps_dir.display()
    );

    let probe_src = build_feature_probe_source();
    let probe_out = env::temp_dir().join(format!("milp_probe_{}.rmeta", std::process::id()));

    for (_, candidate) in &candidates {
        if probe_rlib(rustc, deps_dir, candidate, &probe_out, &probe_src) {
            let _ = fs::remove_file(&probe_out);
            return candidate.clone();
        }
    }
    let _ = fs::remove_file(&probe_out);

    // Fallback to most recently modified rlib if probe failed for all candidates.
    candidates
        .into_iter()
        .next()
        .map(|(_, path)| path)
        .expect("non-empty candidate list")
}

fn build_feature_probe_source() -> String {
    let mut src = String::from("pub fn _probe() {\n    let _ = milp::model::Model::new();\n");
    if cfg!(feature = "mps") {
        src.push_str("    let _ = milp::mps::load_str;\n");
    }
    if cfg!(feature = "vipr") {
        src.push_str("    let _ = milp::certificate::verify_vipr_str;\n");
    }
    src.push_str("}\n");
    src
}

fn probe_rlib(
    rustc: &std::ffi::OsStr,
    deps_dir: &Path,
    rlib: &Path,
    probe_out: &Path,
    probe_src: &str,
) -> bool {
    let Ok(mut child) = Command::new(rustc)
        .arg("--edition")
        .arg("2024")
        .arg("--crate-type")
        .arg("lib")
        .arg("--emit=metadata")
        .arg("-o")
        .arg(probe_out)
        .arg("-L")
        .arg(format!("dependency={}", deps_dir.display()))
        .arg("--extern")
        .arg(format!("milp={}", rlib.display()))
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };

    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(probe_src.as_bytes());
    }
    child.wait().is_ok_and(|status| status.success())
}

fn normalize_stderr(raw: &str, ui_dir: &Path, manifest_dir: &Path) -> String {
    let ui_str = ui_dir.to_string_lossy();
    let manifest_str = manifest_dir.to_string_lossy();
    let replaced = raw
        .replace(ui_str.as_ref(), "$DIR")
        .replace(manifest_str.as_ref(), "$CARGO_MANIFEST_DIR")
        .replace('\r', "");

    let trailing_newline = replaced.ends_with('\n');
    let out: Vec<String> = replaced.lines().map(normalize_rust_src_line).collect();
    let mut joined = out.join("\n");
    if trailing_newline && !joined.is_empty() {
        joined.push('\n');
    }
    joined
}

fn normalize_rust_src_line(line: &str) -> String {
    for marker in ["--> ", "::: "] {
        if let Some((prefix, rest)) = line.split_once(marker)
            && let Some(normalized) = normalize_rust_src_path(rest)
        {
            return format!("{prefix}{marker}{normalized}");
        }
    }
    line.to_owned()
}

fn normalize_rust_src_path(rest: &str) -> Option<String> {
    let rest_fwd = rest.replace('\\', "/");
    let is_abs_unix = rest_fwd.starts_with('/');
    let is_abs_win = rest_fwd.as_bytes().get(1..3) == Some(b":/")
        && rest_fwd
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphabetic);
    if !is_abs_unix && !is_abs_win {
        return None;
    }

    const RUSTLIB_PREFIX: &str = "/lib/rustlib/src/rust";
    const RUSTLIB_MARKER: &str = "/lib/rustlib/src/rust/library/";
    if let Some(idx) = rest_fwd.find(RUSTLIB_MARKER)
        && let Some(suffix) = rest_fwd.get(idx + RUSTLIB_PREFIX.len()..)
    {
        return Some(format!("$RUST_SRC{suffix}"));
    }

    for lib_marker in [
        "/library/core/",
        "/library/alloc/",
        "/library/std/",
        "/library/proc_macro/",
        "/library/test/",
    ] {
        if let Some(idx) = rest_fwd.find(lib_marker)
            && let Some(suffix) = rest_fwd.get(idx..)
        {
            return Some(format!("$RUST_SRC{suffix}"));
        }
    }

    None
}

#[test]
fn normalize_stderr_strips_sysroot_library_prefixes() {
    let ui = Path::new("/workspace/crates/milp/tests/ui");
    let manifest = Path::new("/workspace/crates/milp");
    let raw = "\
error[E0080]: evaluation panicked
  --> /workspace/crates/milp/tests/ui/case.rs:1:1
  --> /sysroot/toolchains/stable/lib/rustlib/src/rust/library/core/src/panic.rs:62:9
  --> /rustc/deadbeef/library/core/src/panic.rs:62:9
  --> C:\\sysroot\\toolchains\\lib\\rustlib\\src\\rust\\library\\std\\src\\panicking.rs:10:5
";
    let got = normalize_stderr(raw, ui, manifest);
    let expected = "\
error[E0080]: evaluation panicked
  --> $DIR/case.rs:1:1
  --> $RUST_SRC/library/core/src/panic.rs:62:9
  --> $RUST_SRC/library/core/src/panic.rs:62:9
  --> $RUST_SRC/library/std/src/panicking.rs:10:5
";
    assert_eq!(got, expected);
}

fn assert_stderr_matches(rs_path: &Path, expected: &str, actual: &str) {
    let expected_signatures: Vec<&str> = expected
        .lines()
        .map(str::trim)
        .filter(|line| {
            line.starts_with("error[")
                || line.starts_with("error:")
                || line.contains("the evaluated program panicked at")
        })
        .collect();

    assert!(
        !expected_signatures.is_empty(),
        "baseline .stderr for {} contains no expected error signatures",
        rs_path.display()
    );

    for sig in &expected_signatures {
        assert!(
            actual.contains(sig),
            "UI case {} diagnostic mismatch:\nexpected error signature: {sig}\n\nactual stderr:\n{actual}",
            rs_path.display()
        );
    }

    let expected_count = expected_signatures
        .iter()
        .filter(|l| l.starts_with("error["))
        .count();
    let actual_count = actual
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("error["))
        .count();
    assert_eq!(
        actual_count,
        expected_count,
        "UI case {} produced {actual_count} coded errors, expected {expected_count}.\nActual stderr:\n{actual}",
        rs_path.display()
    );
}
