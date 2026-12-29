//! Local SHA-256-verified fixture cache and downloader for Netlib and MIPLIB 2017.

use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::{fmt, fs};

use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;

use crate::catalog::{MiplibItem, NetlibItem};
use crate::emps::Emps;
use crate::netlib_gen::NetlibGen;

/// Outcome of fetching a single catalog item into the cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FetchStatus {
    /// Already present locally and verified against the catalog digest.
    Cached,
    /// Downloaded, verified, and stored atomically in the cache.
    Fetched,
}

/// Summary of fetching a collection of catalog items.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FetchReport {
    /// Suite label (`netlib` or `miplib`).
    pub suite: &'static str,
    /// Count of newly downloaded items.
    pub fetched: usize,
    /// Count of already-cached verified items.
    pub cached: usize,
    /// Destination directory containing the suite cache.
    pub dir: PathBuf,
}

impl fmt::Display for FetchReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "fetch {}: fetched={} cached={} dir={}",
            self.suite,
            self.fetched,
            self.cached,
            self.dir.display()
        )
    }
}

/// Root directory owning SHA-256-verified Netlib and MIPLIB 2017 fixture caches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cache {
    root: PathBuf,
}

impl Cache {
    /// Wraps an explicit cache root path.
    #[must_use]
    pub const fn new(root: PathBuf) -> Self {
        Self { root }
    }

    /// Resolves the cache root from `override_dir`, `$MILP_BENCH_CACHE`, or
    /// `$HOME/.cache/milp/benchmarks`.
    ///
    /// # Panics
    ///
    /// Panics if no override or environment variable is available.
    #[must_use]
    pub fn resolve(override_dir: Option<&Path>) -> Self {
        if let Some(dir) = override_dir {
            return Self::new(dir.to_path_buf());
        }
        if let Some(val) = std::env::var_os("MILP_BENCH_CACHE")
            && !val.is_empty()
        {
            return Self::new(PathBuf::from(val));
        }
        if let Some(home) = std::env::var_os("HOME")
            && !home.is_empty()
        {
            return Self::new(
                PathBuf::from(home)
                    .join(".cache")
                    .join("milp")
                    .join("benchmarks"),
            );
        }
        panic!(
            "cannot determine cache directory: pass --cache, set $MILP_BENCH_CACHE, or set $HOME"
        );
    }

    /// Cache root directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Subdirectory storing Netlib fixtures.
    #[must_use]
    pub fn netlib_dir(&self) -> PathBuf {
        self.root.join("netlib")
    }

    /// Subdirectory storing MIPLIB 2017 fixtures.
    #[must_use]
    pub fn miplib_dir(&self) -> PathBuf {
        self.root.join("miplib")
    }

    /// Loads and SHA-256-verifies plain-text MPS content for `item` from `dir`, returning `None`
    /// if missing or failing digest verification.
    #[must_use]
    pub fn try_load_netlib_from(dir: &Path, item: &NetlibItem) -> Option<String> {
        let plain = dir.join(format!("{}.mps", item.name));
        if plain.exists() {
            let text = fs::read_to_string(&plain).ok()?;
            return item.mps_digest.matches(text.as_bytes()).then_some(text);
        }
        let gz = dir.join(format!("{}.mps.gz", item.name));
        if gz.exists() {
            let bytes = fs::read(&gz).ok()?;
            let text = Self::try_gunzip(&bytes)?;
            return item.mps_digest.matches(text.as_bytes()).then_some(text);
        }
        let raw_path = [
            dir.join(&item.name),
            dir.join("lp-data").join(&item.name),
            dir.join("infeas").join(&item.name),
            dir.join(format!("{}.gz", item.name)),
            dir.join("kennington").join(format!("{}.gz", item.name)),
        ]
        .into_iter()
        .find(|p| p.exists())?;
        let bytes = fs::read(&raw_path).ok()?;
        if !item.fetched_digest.matches(&bytes) {
            return None;
        }
        let expanded = Self::try_expand_netlib_raw(item, &bytes, Self::is_gz(&raw_path))?;
        item.mps_digest
            .matches(expanded.as_bytes())
            .then_some(expanded)
    }

    /// Loads and SHA-256-verifies plain-text MPS content for `item` from `dir`.
    ///
    /// # Panics
    ///
    /// Panics if the fixture is missing or fails verification.
    #[must_use]
    pub fn load_netlib_from(dir: &Path, item: &NetlibItem) -> String {
        Self::try_load_netlib_from(dir, item).unwrap_or_else(|| {
            panic!(
                "missing or corrupt Netlib fixture `{}` in `{}`",
                item.name,
                dir.display()
            )
        })
    }

    /// Loads and SHA-256-verifies plain-text MPS content for `item` from this cache.
    #[must_use]
    pub fn load_netlib(&self, item: &NetlibItem) -> String {
        Self::load_netlib_from(&self.netlib_dir(), item)
    }

    /// Verifies `<dir>/<name>.mps.gz`, returning `None` if missing or mismatched.
    #[must_use]
    pub fn try_verify_miplib_in(dir: &Path, item: &MiplibItem) -> Option<PathBuf> {
        let path = dir.join(format!("{}.mps.gz", item.name));
        let bytes = fs::read(&path).ok()?;
        item.digest.matches(&bytes).then_some(path)
    }

    /// Ensures `item` is cached and verified under `<cache>/netlib`.
    ///
    /// # Panics
    ///
    /// Panics on download, digest mismatch, EMPS expansion, or I/O failure.
    #[must_use]
    pub fn fetch_netlib(&self, item: &NetlibItem) -> FetchStatus {
        let dir = self.netlib_dir();
        Self::create_dir(&dir);
        if Self::try_load_netlib_from(&dir, item).is_some() {
            return FetchStatus::Cached;
        }
        let tmp_raw = dir.join(format!(".{}.raw.tmp", item.name));
        let raw_bytes = Self::download(&item.url, &tmp_raw);
        item.fetched_digest.verify(&item.name, &raw_bytes);
        let mps_text = Self::expand_netlib_raw(item, &raw_bytes, Self::is_gz(Path::new(&item.url)));
        item.mps_digest.verify(&item.name, mps_text.as_bytes());
        let tmp_gz = dir.join(format!(".{}.mps.gz.tmp", item.name));
        let final_gz = dir.join(format!("{}.mps.gz", item.name));
        Self::write_atomic(&tmp_gz, &final_gz, &Self::gzip(mps_text.as_bytes()));
        FetchStatus::Fetched
    }

    /// Ensures `item` is cached and verified under `<cache>/miplib`.
    ///
    /// # Panics
    ///
    /// Panics on download, digest mismatch, or I/O failure.
    #[must_use]
    pub fn fetch_miplib(&self, item: &MiplibItem) -> FetchStatus {
        let dir = self.miplib_dir();
        Self::create_dir(&dir);
        if Self::try_verify_miplib_in(&dir, item).is_some() {
            return FetchStatus::Cached;
        }
        let tmp = dir.join(format!(".{}.mps.gz.tmp", item.name));
        let final_path = dir.join(format!("{}.mps.gz", item.name));
        let bytes = Self::download(&item.upstream_url(), &tmp);
        item.digest.verify(&item.name, &bytes);
        Self::write_atomic(&tmp, &final_path, &bytes);
        FetchStatus::Fetched
    }

    /// Fetches all selected Netlib items, returning a summary report.
    #[must_use]
    pub fn fetch_netlib_all(&self, items: &[&NetlibItem]) -> FetchReport {
        Self::fetch_many("netlib", self.netlib_dir(), items, |item| {
            (item.name.as_str(), self.fetch_netlib(item))
        })
    }

    /// Fetches all selected MIPLIB items, returning a summary report.
    #[must_use]
    pub fn fetch_miplib_all(&self, items: &[&MiplibItem]) -> FetchReport {
        Self::fetch_many("miplib", self.miplib_dir(), items, |item| {
            (item.name.as_str(), self.fetch_miplib(item))
        })
    }

    fn fetch_many<T>(
        suite: &'static str,
        dir: PathBuf,
        items: &[T],
        f: impl Fn(&T) -> (&str, FetchStatus),
    ) -> FetchReport {
        let (mut fetched, mut cached) = (0_usize, 0_usize);
        for item in items {
            let (name, status) = f(item);
            match status {
                FetchStatus::Cached => cached += 1,
                FetchStatus::Fetched => {
                    fetched += 1;
                    eprintln!("fetched {suite}/{name} (SHA-256 verified)");
                }
            }
        }
        FetchReport {
            suite,
            fetched,
            cached,
            dir,
        }
    }

    fn download(url: &str, tmp: &Path) -> Vec<u8> {
        let status = Command::new("curl")
            .arg("-fsSL")
            .arg("--retry")
            .arg("3")
            .arg("-A")
            .arg("milp-bench/0.1")
            .arg("-o")
            .arg(tmp)
            .arg(url)
            .status()
            .unwrap_or_else(|err| panic!("failed to spawn curl for `{url}`: {err}"));
        if !status.success() {
            Self::remove_temp(tmp);
            panic!("curl failed for `{url}` with status {status}");
        }
        let bytes =
            fs::read(tmp).unwrap_or_else(|err| panic!("failed to read `{}`: {err}", tmp.display()));
        Self::remove_temp(tmp);
        bytes
    }

    fn try_expand_netlib_raw(item: &NetlibItem, raw_bytes: &[u8], is_gz: bool) -> Option<String> {
        let text = if is_gz {
            Self::try_gunzip(raw_bytes)?
        } else {
            String::from_utf8(raw_bytes.to_vec()).ok()?
        };
        Some(Self::expand_netlib_text(&item.url, &text))
    }

    fn expand_netlib_raw(item: &NetlibItem, raw_bytes: &[u8], is_gz: bool) -> String {
        let text = if is_gz {
            Self::try_gunzip(raw_bytes)
                .unwrap_or_else(|| panic!("failed to decompress `{}`", item.url))
        } else {
            String::from_utf8(raw_bytes.to_vec())
                .unwrap_or_else(|err| panic!("invalid UTF-8 in `{}`: {err}", item.url))
        };
        Self::expand_netlib_text(&item.url, &text)
    }

    fn expand_netlib_text(url: &str, text: &str) -> String {
        if url.ends_with("/stocfor3") {
            NetlibGen::expand_stocfor3(text)
        } else if url.ends_with("/truss") {
            NetlibGen::expand_truss(text)
        } else if url.contains("/generators/qap/data.") {
            NetlibGen::expand_qap(text)
        } else {
            Emps::expand(text)
        }
    }

    fn is_gz(path: &Path) -> bool {
        path.extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gz"))
    }

    fn create_dir(path: &Path) {
        fs::create_dir_all(path)
            .unwrap_or_else(|err| panic!("failed to create `{}`: {err}", path.display()));
    }

    fn try_gunzip(bytes: &[u8]) -> Option<String> {
        let mut text = String::new();
        GzDecoder::new(bytes).read_to_string(&mut text).ok()?;
        Some(text)
    }

    fn gzip(input: &[u8]) -> Vec<u8> {
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder
            .write_all(input)
            .expect("gzip compression write failed");
        encoder.finish().expect("gzip compression finish failed")
    }

    fn write_atomic(tmp: &Path, final_path: &Path, bytes: &[u8]) {
        fs::write(tmp, bytes).unwrap_or_else(|err| {
            Self::remove_temp(tmp);
            panic!("failed to write `{}`: {err}", tmp.display());
        });
        fs::rename(tmp, final_path).unwrap_or_else(|err| {
            Self::remove_temp(tmp);
            panic!(
                "failed to rename `{}` -> `{}`: {err}",
                tmp.display(),
                final_path.display()
            );
        });
    }

    fn remove_temp(path: &Path) {
        if let Err(err) = fs::remove_file(path)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            eprintln!(
                "warning: failed to remove temporary file `{}`: {err}",
                path.display()
            );
        }
    }
}
