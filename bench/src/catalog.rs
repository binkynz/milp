//! Validated Netlib and MIPLIB 2017 benchmark catalogs and intrinsic selectors.
//!
//! Catalogs parse and validate every SHA-256 digest, group/class tag, and published reference
//! value once at load time. Filtering relies strictly on intrinsic instance attributes (name,
//! Netlib group, MIPLIB class, or published status).

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use crate::digest::Digest;
use crate::reference::{MiplibBound, NetlibRef};

crate::define_tag_enum! {
    /// Intrinsic sub-suite group in `manifests/netlib.tsv`.
    pub enum NetlibGroup {
        /// Standard Netlib LP collection.
        Netlib => "netlib",
        /// Kennington LP collection.
        Kennington => "kennington",
        /// Netlib infeasible LP collection.
        Infeas => "infeas",
    }
}

crate::define_tag_enum! {
    /// Intrinsic MIPLIB 2017 structural class in `manifests/miplib.tsv`.
    pub enum MiplibClass {
        /// Boxing class.
        Boxing => "boxing",
        /// Core class.
        Core => "core",
        /// Free class.
        Free => "free",
        /// Large class.
        Large => "large",
        /// Mixed class.
        Mixed => "mixed",
        /// Scaling class.
        Scaling => "scaling",
    }
}

/// Validated selector filtering catalog items by intrinsic attributes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Selector {
    tokens: Option<BTreeSet<String>>,
}

impl Selector {
    /// Selects every item in the catalog.
    #[must_use]
    pub const fn all() -> Self {
        Self { tokens: None }
    }

    /// Parses an optional comma-separated list of names, groups, classes, or status tags.
    #[must_use]
    pub fn parse(csv: Option<&str>) -> Self {
        let tokens = csv.map(|text| {
            text.split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .collect::<BTreeSet<_>>()
        });
        Self {
            tokens: tokens.filter(|set| !set.is_empty()),
        }
    }

    /// Returns `true` when `item` matches this selector by name, [`NetlibGroup`], or status tag.
    #[must_use]
    pub fn matches_netlib(&self, item: &NetlibItem) -> bool {
        self.tokens.as_ref().is_none_or(|set| {
            set.contains(&item.name)
                || set.contains(item.group.as_str())
                || item
                    .reference
                    .as_ref()
                    .is_some_and(|r| set.contains(r.status_tag()))
        })
    }

    /// Returns `true` when `item` matches this selector by name, [`MiplibClass`], or status tag.
    #[must_use]
    pub fn matches_miplib(&self, item: &MiplibItem) -> bool {
        self.tokens.as_ref().is_none_or(|set| {
            set.contains(&item.name)
                || set.contains(item.class.as_str())
                || set.contains(item.bound.status_tag())
        })
    }

    fn manifest_path(file: &str) -> PathBuf {
        let rel = Path::new("bench").join("manifests").join(file);
        if rel.exists() {
            return rel;
        }
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("manifests")
            .join(file)
    }

    fn load_rows<T>(
        path: &Path,
        expected_cols: usize,
        parse_row: impl Fn(&[&str], usize) -> T,
    ) -> Vec<T> {
        let text = fs::read_to_string(path)
            .unwrap_or_else(|err| panic!("failed to read catalog `{}`: {err}", path.display()));
        let mut items = Vec::new();
        let mut saw_header = false;
        for (idx, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if !saw_header && trimmed.starts_with("name\t") {
                saw_header = true;
                continue;
            }
            let fields: Vec<&str> = line.split('\t').collect();
            assert_eq!(
                fields.len(),
                expected_cols,
                "catalog `{}` line {}: expected {expected_cols} columns, found {}",
                path.display(),
                idx + 1,
                fields.len()
            );
            items.push(parse_row(&fields, idx + 1));
        }
        items
    }
}

/// One validated entry in the Netlib LP + Kennington catalog.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NetlibItem {
    /// Instance name.
    pub name: String,
    /// Intrinsic sub-suite group.
    pub group: NetlibGroup,
    /// Upstream archive URL.
    pub url: String,
    /// Expected digest of the downloaded archive file.
    pub fetched_digest: Digest,
    /// Expected digest of the expanded plain-text MPS file.
    pub mps_digest: Digest,
    /// Validated published reference (optimal value or infeasibility), if available.
    pub reference: Option<NetlibRef>,
}

/// Validated catalog of Netlib LP + Kennington instances.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Netlib {
    items: Vec<NetlibItem>,
}

impl Netlib {
    /// Default manifest path (`bench/manifests/netlib.tsv` or crate root).
    #[must_use]
    pub fn default_path() -> PathBuf {
        Selector::manifest_path("netlib.tsv")
    }

    /// Loads the default Netlib catalog.
    #[must_use]
    pub fn load_default() -> Self {
        Self::load(&Self::default_path())
    }

    /// Loads a Netlib catalog from `override_path` or the default path.
    #[must_use]
    pub fn load_or_default(override_path: Option<&Path>) -> Self {
        override_path.map_or_else(Self::load_default, Self::load)
    }

    /// Loads and validates a Netlib catalog TSV from `path`.
    ///
    /// # Panics
    ///
    /// Panics if the file cannot be read or any row is malformed.
    #[must_use]
    pub fn load(path: &Path) -> Self {
        let items = Selector::load_rows(path, 6, |fields, line_no| {
            let [name, group_raw, url, sha_f, sha_m, val] = fields else {
                panic!(
                    "catalog `{}` line {line_no}: expected 6 columns",
                    path.display()
                );
            };
            let group = NetlibGroup::parse(group_raw).unwrap_or_else(|| {
                panic!(
                    "catalog `{}` line {line_no}: unknown Netlib group `{group_raw}`",
                    path.display()
                )
            });
            NetlibItem {
                name: (*name).to_owned(),
                group,
                url: (*url).to_owned(),
                fetched_digest: Digest::parse(sha_f),
                mps_digest: Digest::parse(sha_m),
                reference: (*val != "-").then(|| NetlibRef::parse(val)),
            }
        });
        Self { items }
    }

    /// Borrows all catalog items.
    #[must_use]
    pub fn items(&self) -> &[NetlibItem] {
        &self.items
    }

    /// Looks up an instance by exact name.
    ///
    /// # Panics
    ///
    /// Panics if no catalog entry matches `name`.
    #[must_use]
    pub fn find(&self, name: &str) -> &NetlibItem {
        self.items
            .iter()
            .find(|item| item.name == name)
            .unwrap_or_else(|| panic!("unknown instance `{name}` in netlib catalog"))
    }

    /// Returns all catalog items matching `selector` in catalog order.
    #[must_use]
    pub fn select(&self, selector: &Selector) -> Vec<&NetlibItem> {
        self.items
            .iter()
            .filter(|item| selector.matches_netlib(item))
            .collect()
    }
}

/// One validated entry in the MIPLIB 2017 catalog.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MiplibItem {
    /// Instance name.
    pub name: String,
    /// Expected digest of `<name>.mps.gz`.
    pub digest: Digest,
    /// Validated published reference status and value.
    pub bound: MiplibBound,
    /// Intrinsic MIPLIB 2017 structural class.
    pub class: MiplibClass,
}

impl MiplibItem {
    /// Upstream download URL for this instance.
    #[must_use]
    pub fn upstream_url(&self) -> String {
        format!(
            "https://miplib.zib.de/WebData/instances/{}.mps.gz",
            self.name
        )
    }
}

/// Validated catalog of MIPLIB 2017 benchmark instances.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Miplib {
    items: Vec<MiplibItem>,
}

impl Miplib {
    /// Default manifest path (`bench/manifests/miplib.tsv` or crate root).
    #[must_use]
    pub fn default_path() -> PathBuf {
        Selector::manifest_path("miplib.tsv")
    }

    /// Loads the default MIPLIB 2017 catalog.
    #[must_use]
    pub fn load_default() -> Self {
        Self::load(&Self::default_path())
    }

    /// Loads a MIPLIB catalog from `override_path` or the default path.
    #[must_use]
    pub fn load_or_default(override_path: Option<&Path>) -> Self {
        override_path.map_or_else(Self::load_default, Self::load)
    }

    /// Loads and validates a MIPLIB 2017 catalog TSV from `path`.
    ///
    /// # Panics
    ///
    /// Panics if the file cannot be read or any row is malformed.
    #[must_use]
    pub fn load(path: &Path) -> Self {
        let items = Selector::load_rows(path, 5, |fields, line_no| {
            let [name, sha, status_raw, val, class_raw] = fields else {
                panic!(
                    "catalog `{}` line {line_no}: expected 5 columns",
                    path.display()
                );
            };
            let class = MiplibClass::parse(class_raw).unwrap_or_else(|| {
                panic!(
                    "catalog `{}` line {line_no}: unknown MIPLIB class `{class_raw}`",
                    path.display()
                )
            });
            MiplibItem {
                name: (*name).to_owned(),
                digest: Digest::parse(sha),
                bound: MiplibBound::parse(status_raw, (*val != "-").then_some(*val)),
                class,
            }
        });
        Self { items }
    }

    /// Borrows all catalog items.
    #[must_use]
    pub fn items(&self) -> &[MiplibItem] {
        &self.items
    }

    /// Looks up an instance by exact name.
    ///
    /// # Panics
    ///
    /// Panics if no catalog entry matches `name`.
    #[must_use]
    pub fn find(&self, name: &str) -> &MiplibItem {
        self.items
            .iter()
            .find(|item| item.name == name)
            .unwrap_or_else(|| panic!("unknown instance `{name}` in miplib catalog"))
    }

    /// Returns all catalog items matching `selector` in catalog order.
    #[must_use]
    pub fn select(&self, selector: &Selector) -> Vec<&MiplibItem> {
        self.items
            .iter()
            .filter(|item| selector.matches_miplib(item))
            .collect()
    }
}
