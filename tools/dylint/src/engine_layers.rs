use std::collections::BTreeSet;

use rustc_hir::def::Res;
use rustc_hir::def_id::{DefId, LOCAL_CRATE};
use rustc_hir::{HirId, Item, ItemKind, Node, Path};
use rustc_lint::{LateContext, LateLintPass};
use rustc_lint_defs::{declare_lint, impl_lint_pass};
use rustc_span::Span;

use crate::util::{def_path_segments, emit_hir_lint};

declare_lint! {
    /// Enforces downward module layer imports and inline paths per crate DAG table.
    pub ENGINE_MODULE_LAYERS,
    Deny,
    "import or path violates crate module layer ordering"
}

/// Holds the byte ranges already reported, so one source span yields at most one diagnostic.
#[derive(Default)]
pub struct EngineModuleLayers {
    reported: BTreeSet<(u32, u32)>,
}

impl_lint_pass!(EngineModuleLayers => [ENGINE_MODULE_LAYERS]);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Layer {
    rank: u8,
    module: &'static str,
}

#[derive(Clone, Copy)]
struct CrateLayers {
    crate_name: &'static str,
    prefix: Option<&'static str>,
    root_layers: &'static [Layer],
    layers: &'static [Layer],
    allow_same_rank: bool,
    summary: &'static str,
}

const MILP_API_LAYER: Layer = Layer { rank: 5, module: "api" };

const MILP_ENGINE_LAYERS: &[Layer] = &[
    Layer { rank: 0, module: "policy" },
    Layer { rank: 1, module: "lp" },
    Layer { rank: 2, module: "domain" },
    Layer { rank: 3, module: "presolve" },
    Layer { rank: 3, module: "cuts" },
    Layer { rank: 3, module: "sym" },
    Layer { rank: 3, module: "heur" },
    Layer { rank: 3, module: "cert" },
    Layer { rank: 4, module: "search" },
];

const MILP_CORE_LAYERS: &[Layer] = &[
    Layer { rank: 0, module: "invariant" },
    Layer { rank: 0, module: "units" },
    Layer { rank: 0, module: "rng" },
    Layer { rank: 0, module: "index" },
    Layer { rank: 1, module: "util" },
    Layer { rank: 2, module: "coord" },
    Layer { rank: 2, module: "domain" },
    Layer { rank: 2, module: "sparse" },
    Layer { rank: 3, module: "clock" },
    Layer { rank: 3, module: "exec" },
    Layer { rank: 3, module: "pacing" },
    Layer { rank: 4, module: "raw" },
    Layer { rank: 4, module: "problem" },
    Layer { rank: 4, module: "scale" },
    Layer { rank: 4, module: "space" },
    Layer { rank: 5, module: "proof" },
    Layer { rank: 5, module: "check" },
];

const CRATE_LAYER_TABLES: &[CrateLayers] = &[
    CrateLayers {
        crate_name: "milp",
        prefix: Some("engine"),
        root_layers: &[MILP_API_LAYER],
        layers: MILP_ENGINE_LAYERS,
        allow_same_rank: false,
        summary: "policy(0) <- lp(1) <- domain(2) <- {presolve, cuts, sym, heur, cert}(3) <- search(4) <- api(5)",
    },
    CrateLayers {
        crate_name: "milp_core",
        prefix: None,
        root_layers: &[],
        layers: MILP_CORE_LAYERS,
        allow_same_rank: true,
        summary: "{invariant, units, rng, index}(0) <- util(1) <- {coord, domain, sparse}(2) <- {clock, exec, pacing}(3) <- {raw, problem, scale, space}(4) <- {proof, check}(5)",
    },
    // Placeholder slot for `milp_simplex` (L0..L9) — uncomment once module boundaries are finalized.
    // CrateLayers {
    //     crate_name: "milp_simplex",
    //     prefix: None,
    //     root_layers: &[],
    //     layers: MILP_SIMPLEX_LAYERS,
    //     allow_same_rank: false,
    //     summary: "L0 <- L1 <- L2 <- L3 <- L4 <- L5 <- L6 <- L7 <- L8 <- L9",
    // },
];

fn active_table(cx: &LateContext<'_>) -> Option<&'static CrateLayers> {
    let krate = cx.tcx.crate_name(LOCAL_CRATE);
    let name = krate.as_str();
    CRATE_LAYER_TABLES
        .iter()
        .find(|table| table.crate_name == name)
}

fn classify_layer(table: &CrateLayers, segments: &[String]) -> Option<Layer> {
    let first = segments.first()?;
    if let Some(root) = table
        .root_layers
        .iter()
        .copied()
        .find(|layer| layer.module == first)
    {
        return Some(root);
    }
    let module = match table.prefix {
        Some(prefix) => {
            if first != prefix {
                return None;
            }
            segments.get(1)?
        }
        None => first,
    };
    table
        .layers
        .iter()
        .copied()
        .find(|layer| layer.module == module)
}

fn layer_import_allowed(table: &CrateLayers, src: Layer, dst: Layer) -> bool {
    src.module == dst.module
        || if table.allow_same_rank {
            dst.rank <= src.rank
        } else {
            dst.rank < src.rank
        }
}

/// Returns the layer of a local target that `src` must not depend on.
fn forbidden_layer(
    cx: &LateContext<'_>,
    table: &CrateLayers,
    src: Layer,
    target: DefId,
) -> Option<Layer> {
    if !target.is_local() {
        return None;
    }
    classify_layer(table, &def_path_segments(cx, target))
        .filter(|dst| !layer_import_allowed(table, src, *dst))
}

impl EngineModuleLayers {
    fn report(
        &mut self,
        cx: &LateContext<'_>,
        table: &CrateLayers,
        span: Span,
        src: Layer,
        dst: Layer,
        action: &str,
    ) {
        if !self.reported.insert((span.lo().0, span.hi().0)) {
            return;
        }
        let rule = if table.allow_same_rank {
            "dependencies must follow downward layer order"
        } else {
            "dependencies must strictly follow downward layer order"
        };
        emit_hir_lint(
            cx,
            ENGINE_MODULE_LAYERS,
            span,
            format!(
                "module `{}` (layer {}) must not {action} `{}` (layer {})",
                src.module, src.rank, dst.module, dst.rank
            ),
            Some(format!("{rule}: {}", table.summary)),
        );
    }
}

fn is_in_use_item(cx: &LateContext<'_>, hir_id: HirId) -> bool {
    std::iter::once(cx.tcx.hir_node(hir_id))
        .chain(cx.tcx.hir_parent_iter(hir_id).map(|(_, node)| node))
        .any(|node| matches!(node, Node::Item(item) if matches!(item.kind, ItemKind::Use(..))))
}

impl<'tcx> LateLintPass<'tcx> for EngineModuleLayers {
    fn check_item(&mut self, cx: &LateContext<'tcx>, item: &'tcx Item<'tcx>) {
        let ItemKind::Use(use_tree) = item.kind else {
            return;
        };
        if item.span.from_expansion() {
            return;
        }
        let Some(table) = active_table(cx) else {
            return;
        };
        let Some(src) = classify_layer(
            table,
            &def_path_segments(cx, item.owner_id.def_id.to_def_id()),
        ) else {
            return;
        };
        for per_ns in use_tree.resolutions() {
            for res in per_ns.present_items() {
                if let Res::Def(_kind, target) = res
                    && let Some(dst) = forbidden_layer(cx, table, src, target)
                {
                    self.report(cx, table, item.span, src, dst, "import from");
                    return;
                }
            }
        }
    }

    /// Covers every resolved inline path: expressions, types, patterns and trait references.
    fn check_path(&mut self, cx: &LateContext<'tcx>, path: &Path<'tcx>, hir_id: HirId) {
        // A single-segment path is either local or already reported at its import.
        if path.segments.len() < 2 || path.span.from_expansion() {
            return;
        }
        let Some(table) = active_table(cx) else {
            return;
        };
        let Res::Def(_kind, target) = path.res else {
            return;
        };
        // `use` paths are reported once, on the whole item, by `check_item`.
        if is_in_use_item(cx, hir_id) {
            return;
        }
        let src_module = cx.tcx.parent_module(hir_id).to_def_id();
        if let Some(src) = classify_layer(table, &def_path_segments(cx, src_module))
            && let Some(dst) = forbidden_layer(cx, table, src, target)
        {
            self.report(cx, table, path.span, src, dst, "reference");
        }
    }
}
