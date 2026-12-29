use std::collections::{BTreeMap, BTreeSet};

use rustc_hir::def::Res;
use rustc_hir::def_id::{DefId, LOCAL_CRATE};
use rustc_hir::{HirId, Item, ItemKind, Node, Path, UseTree};
use rustc_lint::{LateContext, LateLintPass};
use rustc_lint_defs::{declare_lint, impl_lint_pass};
use rustc_span::Span;
use rustc_span::symbol::Ident;
use serde::Deserialize;

use crate::util::{def_path_segments, emit_hir_lint, is_in_test_code};

declare_lint! {
    /// Enforces downward module layer imports, inline paths, and complete top-level module
    /// classification per configured crate DAG table.
    pub MODULE_LAYERS,
    Deny,
    "import, path, or top-level module violates crate module layer table"
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Config {
    crates: BTreeMap<String, CrateLayers>,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
struct Layer {
    rank: u8,
    module: String,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct CrateLayers {
    prefix: Option<String>,
    allow_same_rank: bool,
    root_layers: Vec<Layer>,
    layers: Vec<Layer>,
}

impl CrateLayers {
    fn summary(&self) -> String {
        let mut by_rank: BTreeMap<u8, Vec<&str>> = BTreeMap::new();
        for layer in self.root_layers.iter().chain(self.layers.iter()) {
            by_rank.entry(layer.rank).or_default().push(&layer.module);
        }
        by_rank
            .into_iter()
            .map(|(rank, mods)| {
                if mods.len() == 1 {
                    format!("{}({rank})", mods[0])
                } else {
                    format!("{{{}}}({rank})", mods.join(", "))
                }
            })
            .collect::<Vec<_>>()
            .join(" <- ")
    }

    fn classify<'a>(&'a self, segments: &[String]) -> Option<&'a Layer> {
        let first = segments.first()?;
        if let Some(root) = self.root_layers.iter().find(|layer| &layer.module == first) {
            return Some(root);
        }
        let module = match self.prefix.as_deref() {
            Some(prefix) => {
                if first != prefix {
                    return None;
                }
                segments.get(1)?
            }
            None => first,
        };
        self.layers.iter().find(|layer| &layer.module == module)
    }

    fn import_allowed(&self, src: &Layer, dst: &Layer) -> bool {
        src.module == dst.module
            || if self.allow_same_rank {
                dst.rank <= src.rank
            } else {
                dst.rank < src.rank
            }
    }
}

/// Holds configured crate DAG tables and the byte ranges already reported, so one source span
/// yields at most one diagnostic.
pub struct LayerDag {
    config: Config,
    reported: BTreeSet<(u32, u32)>,
}

impl LayerDag {
    pub fn from_config() -> Self {
        let config = dylint_linting::config_or_default::<Config>("layer_dag");
        Self {
            config,
            reported: BTreeSet::new(),
        }
    }
}

fn active_table<'a>(config: &'a Config, cx: &LateContext<'_>) -> Option<(&'a str, &'a CrateLayers)> {
    let krate = cx.tcx.crate_name(LOCAL_CRATE);
    let name = krate.as_str();
    config
        .crates
        .get_key_value(name)
        .map(|(k, v)| (k.as_str(), v))
}

fn forbidden_layer<'a>(
    cx: &LateContext<'_>,
    table: &'a CrateLayers,
    src: &Layer,
    target: DefId,
) -> Option<&'a Layer> {
    if !target.is_local() {
        return None;
    }
    table
        .classify(&def_path_segments(cx, target))
        .filter(|dst| !table.import_allowed(src, dst))
}

fn report(
    reported: &mut BTreeSet<(u32, u32)>,
    cx: &LateContext<'_>,
    table: &CrateLayers,
    span: Span,
    src: &Layer,
    dst: &Layer,
    action: &str,
) {
    if !reported.insert((span.lo().0, span.hi().0)) {
        return;
    }
    let rule = if table.allow_same_rank {
        "dependencies must follow downward layer order"
    } else {
        "dependencies must strictly follow downward layer order"
    };
    emit_hir_lint(
        cx,
        MODULE_LAYERS,
        span,
        format!(
            "module `{}` (layer {}) must not {action} `{}` (layer {})",
            src.module, src.rank, dst.module, dst.rank
        ),
        Some(format!("{rule}: {}", table.summary())),
    );
}

fn report_unclassified(
    reported: &mut BTreeSet<(u32, u32)>,
    cx: &LateContext<'_>,
    crate_name: &str,
    table: &CrateLayers,
    span: Span,
    mod_name: &str,
) {
    if !reported.insert((span.lo().0, span.hi().0)) {
        return;
    }
    emit_hir_lint(
        cx,
        MODULE_LAYERS,
        span,
        format!(
            "unclassified module `{mod_name}` in crate `{crate_name}` has no entry in `MODULE_LAYERS`"
        ),
        Some(format!(
            "add `{mod_name}` to the layer table: {}",
            table.summary()
        )),
    );
}

fn check_declared_module(
    reported: &mut BTreeSet<(u32, u32)>,
    cx: &LateContext<'_>,
    crate_name: &str,
    table: &CrateLayers,
    item: &Item<'_>,
    ident: Ident,
) {
    if is_in_test_code(cx, item.hir_id()) {
        return;
    }
    let segments = def_path_segments(cx, item.owner_id.def_id.to_def_id());
    let mod_name = ident.name.as_str();
    let is_checked = match table.prefix.as_deref() {
        None => segments.len() == 1,
        Some(prefix) => {
            segments.len() == 1
                || (segments.len() == 2 && segments.first().is_some_and(|seg| seg == prefix))
        }
    };
    if !is_checked {
        return;
    }
    let is_classified = if segments.len() == 1 {
        match table.prefix.as_deref() {
            None => {
                table.layers.iter().any(|layer| layer.module == mod_name)
                    || table
                        .root_layers
                        .iter()
                        .any(|layer| layer.module == mod_name)
            }
            Some(prefix) => {
                mod_name == prefix
                    || table
                        .root_layers
                        .iter()
                        .any(|layer| layer.module == mod_name)
            }
        }
    } else {
        table.layers.iter().any(|layer| layer.module == mod_name)
    };
    if !is_classified {
        report_unclassified(reported, cx, crate_name, table, ident.span, mod_name);
    }
}

fn check_use_item(
    reported: &mut BTreeSet<(u32, u32)>,
    cx: &LateContext<'_>,
    table: &CrateLayers,
    item: &Item<'_>,
    use_tree: &UseTree<'_>,
) {
    if is_in_test_code(cx, item.hir_id()) {
        return;
    }
    let Some(src) = table.classify(&def_path_segments(cx, item.owner_id.def_id.to_def_id()))
    else {
        return;
    };
    for per_ns in use_tree.resolutions() {
        for res in per_ns.present_items() {
            if let Res::Def(_kind, target) = res
                && let Some(dst) = forbidden_layer(cx, table, src, target)
            {
                report(reported, cx, table, item.span, src, dst, "import from");
                return;
            }
        }
    }
}

impl_lint_pass!(LayerDag => [MODULE_LAYERS]);

fn is_in_use_item(cx: &LateContext<'_>, hir_id: HirId) -> bool {
    std::iter::once(cx.tcx.hir_node(hir_id))
        .chain(cx.tcx.hir_parent_iter(hir_id).map(|(_, node)| node))
        .any(|node| matches!(node, Node::Item(item) if matches!(item.kind, ItemKind::Use(..))))
}

impl<'tcx> LateLintPass<'tcx> for LayerDag {
    fn check_item(&mut self, cx: &LateContext<'tcx>, item: &'tcx Item<'tcx>) {
        if item.span.from_expansion() {
            return;
        }
        let Some((crate_name, table)) = active_table(&self.config, cx) else {
            return;
        };
        match item.kind {
            ItemKind::Mod(ident, _module) => {
                check_declared_module(&mut self.reported, cx, crate_name, table, item, ident);
            }
            ItemKind::Use(use_tree) => {
                check_use_item(&mut self.reported, cx, table, item, &use_tree);
            }
            _ => {}
        }
    }

    /// Covers every resolved inline path: expressions, types, patterns, and trait references.
    fn check_path(&mut self, cx: &LateContext<'tcx>, path: &Path<'tcx>, hir_id: HirId) {
        if path.segments.len() < 2 || path.span.from_expansion() || is_in_test_code(cx, hir_id) {
            return;
        }
        let Some((_crate_name, table)) = active_table(&self.config, cx) else {
            return;
        };
        let Res::Def(_kind, target) = path.res else {
            return;
        };
        if is_in_use_item(cx, hir_id) {
            return;
        }
        let src_module = cx.tcx.parent_module(hir_id).to_def_id();
        if let Some(src) = table.classify(&def_path_segments(cx, src_module))
            && let Some(dst) = forbidden_layer(cx, table, src, target)
        {
            report(&mut self.reported, cx, table, path.span, src, dst, "reference");
        }
    }
}
