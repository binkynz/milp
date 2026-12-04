use std::path::{Path, PathBuf};

// Every file of the crate's sources, tests left out.
fn sources(directory: &Path, found: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(directory).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if path.is_dir() {
            if name != "tests" {
                sources(&path, found);
            }
        } else if name.ends_with(".rs") && name != "tests.rs" {
            found.push(path);
        }
    }
}

// The engine's bounds move only through the node LP, which keeps its trail beside them: no
// source here undoes, tightens or resumes the engine itself.
#[test]
fn only_the_node_lp_moves_the_engines_bounds() {
    let mut found = Vec::new();
    sources(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        &mut found,
    );
    let calls = [".undo(", ".tighten(", ".resume("];

    let offending: Vec<String> = found
        .iter()
        .flat_map(|path| {
            let text: String = std::fs::read_to_string(path)
                .unwrap()
                .split_whitespace()
                .collect();
            calls
                .iter()
                .filter(|call| {
                    ["engine", "engine()", "engine_mut()"]
                        .iter()
                        .any(|holder| text.contains(&format!("{holder}{call}")))
                })
                .map(|call| format!("{}: {call}", path.display()))
                .collect::<Vec<_>>()
        })
        .collect();

    assert!(found.len() > 50, "{} sources read", found.len());
    assert!(offending.is_empty(), "{offending:?}");
}
