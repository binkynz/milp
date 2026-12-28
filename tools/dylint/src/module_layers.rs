use std::collections::BTreeSet;

use rustc_hir::def::Res;
use rustc_hir::def_id::{DefId, LOCAL_CRATE};
use rustc_hir::{HirId, Item, ItemKind, Node, Path, UseTree};
use rustc_lint::{LateContext, LateLintPass};
use rustc_lint_defs::{declare_lint, impl_lint_pass};
use rustc_span::Span;
use rustc_span::symbol::Ident;

use crate::util::{def_path_segments, emit_hir_lint, is_in_test_code};

declare_lint! {
    /// Enforces downward module layer imports, inline paths, and complete top-level module
    /// classification per crate DAG table.
    pub MODULE_LAYERS,
    Deny,
    "import, path, or top-level module violates crate module layer table"
}

/// Holds the byte ranges already reported, so one source span yields at most one diagnostic.
#[derive(Default)]
pub struct ModuleLayers {
    reported: BTreeSet<(u32, u32)>,
}

impl_lint_pass!(ModuleLayers => [MODULE_LAYERS]);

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

// Core arithmetic/conversion modules share rank 0 due to trait impls and lossless cross-conversions;
// `algebra` depends only on rank 0, and solver kernels (`elim`, `linear`) depend only on ranks 0..=1.
const MILP_EXACT_LAYERS: &[Layer] = &[
    Layer { rank: 0, module: "integer" },
    Layer { rank: 0, module: "wide" },
    Layer { rank: 0, module: "vast" },
    Layer { rank: 0, module: "dyadic" },
    Layer { rank: 0, module: "value" },
    Layer { rank: 0, module: "rational" },
    Layer { rank: 0, module: "decimal" },
    Layer { rank: 1, module: "algebra" },
    Layer { rank: 2, module: "elim" },
    Layer { rank: 2, module: "linear" },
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
    Layer { rank: 2, module: "row_origin" },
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

// Strictly downward DAG: codecs (`mps`, `sol`, `vipr`) never import one another laterally.
const MILP_FORMAT_LAYERS: &[Layer] = &[
    Layer { rank: 0, module: "error" },
    Layer { rank: 1, module: "limit" },
    Layer { rank: 2, module: "mps" },
    Layer { rank: 2, module: "sol" },
    Layer { rank: 2, module: "vipr" },
];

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

const MILP_SIMPLEX_ROOT_LAYERS: &[Layer] = &[
    Layer { rank: 0, module: "error" },
    Layer { rank: 1, module: "counter" },
    Layer { rank: 2, module: "slot" },
    Layer { rank: 3, module: "policy" },
    Layer { rank: 4, module: "model" },
    Layer { rank: 11, module: "cert" },
    Layer { rank: 15, module: "outcome" },
    Layer { rank: 16, module: "solve" },
    Layer { rank: 17, module: "session" },
];

const MILP_SIMPLEX_ENGINE_LAYERS: &[Layer] = &[
    Layer { rank: 5, module: "scale" },
    Layer { rank: 6, module: "bound" },
    Layer { rank: 7, module: "factor" },
    Layer { rank: 8, module: "state" },
    Layer { rank: 9, module: "kernel" },
    Layer { rank: 10, module: "phase" },
    Layer { rank: 12, module: "presolve" },
    Layer { rank: 13, module: "primal" },
    Layer { rank: 13, module: "dual" },
    Layer { rank: 13, module: "barrier" },
    Layer { rank: 14, module: "crossover" },
    Layer { rank: 14, module: "sifting" },
];

const CRATE_LAYER_TABLES: &[CrateLayers] = &[
    CrateLayers {
        crate_name: "milp_exact",
        prefix: None,
        root_layers: &[],
        layers: MILP_EXACT_LAYERS,
        allow_same_rank: true,
        summary: "{integer, wide, vast, dyadic, value, rational, decimal}(0) <- algebra(1) <- {elim, linear}(2)",
    },
    CrateLayers {
        crate_name: "milp_core",
        prefix: None,
        root_layers: &[],
        layers: MILP_CORE_LAYERS,
        allow_same_rank: true,
        summary: "{invariant, units, rng, index}(0) <- util(1) <- {coord, domain, sparse, row_origin}(2) <- {clock, exec, pacing}(3) <- {raw, problem, scale, space}(4) <- {proof, check}(5)",
    },
    CrateLayers {
        crate_name: "milp_format",
        prefix: None,
        root_layers: &[],
        layers: MILP_FORMAT_LAYERS,
        allow_same_rank: false,
        summary: "error(0) <- limit(1) <- {mps, sol, vipr}(2)",
    },
    CrateLayers {
        crate_name: "milp",
        prefix: Some("engine"),
        root_layers: &[MILP_API_LAYER],
        layers: MILP_ENGINE_LAYERS,
        allow_same_rank: false,
        summary: "policy(0) <- lp(1) <- domain(2) <- {presolve, cuts, sym, heur, cert}(3) <- search(4) <- api(5)",
    },
    CrateLayers {
        crate_name: "milp_simplex",
        prefix: Some("engine"),
        root_layers: MILP_SIMPLEX_ROOT_LAYERS,
        layers: MILP_SIMPLEX_ENGINE_LAYERS,
        allow_same_rank: false,
        summary: "error(0) <- counter(1) <- slot(2) <- policy(3) <- model(4) <- scale(5) <- bound(6) <- factor(7) <- state(8) <- kernel(9) <- phase(10) <- cert(11) <- presolve(12) <- {primal, dual, barrier}(13) <- {crossover, sifting}(14) <- outcome(15) <- solve(16) <- session(17)",
    },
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

impl ModuleLayers {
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
            MODULE_LAYERS,
            span,
            format!(
                "module `{}` (layer {}) must not {action} `{}` (layer {})",
                src.module, src.rank, dst.module, dst.rank
            ),
            Some(format!("{rule}: {}", table.summary)),
        );
    }

    fn report_unclassified(
        &mut self,
        cx: &LateContext<'_>,
        table: &CrateLayers,
        span: Span,
        mod_name: &str,
    ) {
        if !self.reported.insert((span.lo().0, span.hi().0)) {
            return;
        }
        emit_hir_lint(
            cx,
            MODULE_LAYERS,
            span,
            format!(
                "unclassified module `{mod_name}` in crate `{}` has no entry in `MODULE_LAYERS`",
                table.crate_name
            ),
            Some(format!("add `{mod_name}` to the layer table: {}", table.summary)),
        );
    }

    fn check_declared_module(
        &mut self,
        cx: &LateContext<'_>,
        table: &CrateLayers,
        item: &Item<'_>,
        ident: Ident,
    ) {
        if is_in_test_code(cx, item.hir_id()) {
            return;
        }
        let segments = def_path_segments(cx, item.owner_id.def_id.to_def_id());
        let mod_name = ident.name.as_str();
        let is_checked = match table.prefix {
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
            match table.prefix {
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
            self.report_unclassified(cx, table, ident.span, mod_name);
        }
    }

    fn check_use_item(
        &mut self,
        cx: &LateContext<'_>,
        table: &CrateLayers,
        item: &Item<'_>,
        use_tree: &UseTree<'_>,
    ) {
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
}

fn is_in_use_item(cx: &LateContext<'_>, hir_id: HirId) -> bool {
    std::iter::once(cx.tcx.hir_node(hir_id))
        .chain(cx.tcx.hir_parent_iter(hir_id).map(|(_, node)| node))
        .any(|node| matches!(node, Node::Item(item) if matches!(item.kind, ItemKind::Use(..))))
}

impl<'tcx> LateLintPass<'tcx> for ModuleLayers {
    fn check_item(&mut self, cx: &LateContext<'tcx>, item: &'tcx Item<'tcx>) {
        if item.span.from_expansion() {
            return;
        }
        let Some(table) = active_table(cx) else {
            return;
        };
        match item.kind {
            ItemKind::Mod(ident, _module) => {
                self.check_declared_module(cx, table, item, ident);
            }
            ItemKind::Use(use_tree) => {
                self.check_use_item(cx, table, item, &use_tree);
            }
            _ => {}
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
