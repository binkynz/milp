//! Pure-Rust expanders for Netlib LP generator bundles (`qap8`/`qap12`/`qap15`, `truss`,
//! and `stocfor3`).
//!
//! Netlib distributes these five instances as source generators and data files rather than
//! `emps`-compressed MPS archives. Each expander faithfully mirrors the upstream generator output
//! in pure safe Rust.

mod qap;
mod stocfor;
mod truss;

/// Pure-Rust expander for Netlib LP generator bundles.
#[derive(Clone, Copy, Debug, Default)]
pub struct NetlibGen;

impl NetlibGen {
    /// Expands a Netlib `lp/generators/qap/data.<m>` file into standard MPS text.
    ///
    /// # Panics
    ///
    /// Panics if the input matrix is empty or malformed.
    #[must_use]
    pub fn expand_qap(data: &str) -> String {
        qap::expand(data)
    }

    /// Expands the Netlib `lp/data/truss` shar bundle into standard MPS text.
    ///
    /// # Panics
    ///
    /// Panics if required bundle members are missing or malformed.
    #[must_use]
    pub fn expand_truss(shar: &str) -> String {
        truss::expand(shar)
    }

    /// Expands the Netlib `lp/data/stocfor3` shar bundle into standard MPS text.
    ///
    /// # Panics
    ///
    /// Panics if required bundle members are missing, malformed, or fail `emps` verification.
    #[must_use]
    pub fn expand_stocfor3(shar: &str) -> String {
        stocfor::expand(shar)
    }

    /// Extracts a named member from a Netlib `sed >name <<'//GO.SYSIN DD name' 's/^-//'` shar
    /// bundle, stripping the leading `-` marker on each body line.
    ///
    /// # Panics
    ///
    /// Panics if `filename` is not present or is truncated before its terminator.
    pub(super) fn extract_shar_member(shar: &str, filename: &str) -> String {
        let start_marker = format!("sed >{filename} <<'//GO.SYSIN DD {filename}' 's/^-//'");
        let end_marker = format!("//GO.SYSIN DD {filename}");
        let mut inside = false;
        let mut out = String::new();
        for line in shar.lines() {
            if inside {
                if line == end_marker {
                    return out;
                }
                let stripped = line.strip_prefix('-').unwrap_or(line);
                out.push_str(stripped);
                out.push('\n');
            } else if line == start_marker {
                inside = true;
            }
        }
        assert!(!inside, "netlib_gen: unterminated shar member `{filename}`");
        panic!("netlib_gen: missing shar member `{filename}`");
    }
}
