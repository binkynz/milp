use rustc_ast::Mutability;
use rustc_hir::def::{DefKind, Res};
use rustc_hir::def_id::{DefId, LOCAL_CRATE, LocalDefId};
use rustc_hir::intravisit::FnKind;
use rustc_hir::{Body, Expr, ExprKind, FnDecl, HirId, Item, ItemKind};
use rustc_lint::{LateContext, LateLintPass};
use rustc_lint_defs::{declare_lint, impl_lint_pass};
use rustc_middle::ty::{self, Ty};
use rustc_span::Span;
use serde::Deserialize;

use crate::util::{
    def_path_segments, emit_hir_lint, is_in_test_code, matches_module_prefix, peel_option_box,
};

declare_lint! {
    /// Rejects structs whose fields do not all share one visibility.
    pub MIXED_FIELD_VISIBILITY,
    Deny,
    "struct fields do not share one uniform visibility"
}

declare_lint! {
    /// Rejects function parameters whose type is a tuple containing two or more references.
    pub TUPLE_REF_PARAMS,
    Deny,
    "function parameter is a tuple containing 2 or more reference types"
}

declare_lint! {
    /// Rejects structs that hold more than the configured maximum number of `&mut` fields,
    /// looking through `Option`, `Box`, tuples, and fixed-size arrays.
    pub MUT_BORROW_BAG,
    Deny,
    "struct holds more `&mut` fields than the configured limit"
}

declare_lint! {
    /// Rejects `f64::NAN` and `f32::NAN` sentinels in production code outside configured modules.
    pub NAN_SENTINEL,
    Deny,
    "`f64::NAN` or `f32::NAN` sentinel in production code"
}

#[derive(Deserialize)]
#[serde(default)]
struct Config {
    max_mut_borrows: usize,
    nan_allowed_modules: Vec<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            max_mut_borrows: 3,
            nan_allowed_modules: Vec::new(),
        }
    }
}

pub struct ApiHygiene {
    max_mut_borrows: usize,
    nan_allowed_modules: Vec<String>,
}

impl ApiHygiene {
    pub fn from_config() -> Self {
        let config = dylint_linting::config_or_default::<Config>("api_hygiene");
        Self {
            max_mut_borrows: config.max_mut_borrows,
            nan_allowed_modules: config.nan_allowed_modules,
        }
    }

    fn is_in_nan_allowed_module(&self, cx: &LateContext<'_>, hir_id: HirId) -> bool {
        if self.nan_allowed_modules.is_empty() {
            return false;
        }
        let crate_name = cx.tcx.crate_name(LOCAL_CRATE);
        let mod_id: DefId = cx.tcx.parent_module(hir_id).to_def_id();
        let segs = def_path_segments(cx, mod_id);
        let mut full = Vec::with_capacity(segs.len() + 1);
        full.push(crate_name.as_str());
        full.extend(segs.iter().map(String::as_str));
        matches_module_prefix(&full, &self.nan_allowed_modules)
    }
}

fn count_mut_borrows<'tcx>(cx: &LateContext<'tcx>, ty: Ty<'tcx>) -> usize {
    let peeled = peel_option_box(cx, ty);
    match *peeled.kind() {
        ty::Ref(_, _, Mutability::Mut) => 1,
        ty::Tuple(elems) => elems.iter().map(|elem| count_mut_borrows(cx, elem)).sum(),
        ty::Array(elem, len) => {
            let per_elem = count_mut_borrows(cx, elem);
            if per_elem == 0 {
                return 0;
            }
            let count = len
                .try_to_target_usize(cx.tcx)
                .and_then(|n| usize::try_from(n).ok())
                .unwrap_or(1);
            per_elem.saturating_mul(count)
        }
        _ => 0,
    }
}

impl_lint_pass!(ApiHygiene => [MIXED_FIELD_VISIBILITY, TUPLE_REF_PARAMS, MUT_BORROW_BAG, NAN_SENTINEL]);

impl<'tcx> LateLintPass<'tcx> for ApiHygiene {
    fn check_item(&mut self, cx: &LateContext<'tcx>, item: &'tcx Item<'tcx>) {
        let ItemKind::Struct(ident, _generics, variant_data) = item.kind else {
            return;
        };
        if item.span.from_expansion() || is_in_test_code(cx, item.hir_id()) {
            return;
        }
        let fields = variant_data.fields();
        if let Some((first, rest)) = fields.split_first() {
            let expected = cx.tcx.visibility(first.def_id);
            if rest
                .iter()
                .any(|field| cx.tcx.visibility(field.def_id) != expected)
            {
                emit_hir_lint(
                    cx,
                    MIXED_FIELD_VISIBILITY,
                    item.span,
                    format!("struct `{ident}` mixes field visibilities"),
                    Some(
                        "give every field the same visibility: all `pub`, all `pub(crate)`, all `pub(super)`, or all private".into(),
                    ),
                );
            }
        }
        let mut_field_count: usize = fields
            .iter()
            .map(|field| {
                let ty = cx
                    .tcx
                    .type_of(field.def_id)
                    .instantiate_identity()
                    .skip_normalization();
                count_mut_borrows(cx, ty)
            })
            .sum();
        if mut_field_count > self.max_mut_borrows {
            emit_hir_lint(
                cx,
                MUT_BORROW_BAG,
                item.span,
                format!(
                    "struct `{ident}` holds {mut_field_count} `&mut` fields (max is {})",
                    self.max_mut_borrows
                ),
                Some(
                    "group related mutable state into cohesive domain structs instead of bundling borrows".into(),
                ),
            );
        }
    }

    fn check_fn(
        &mut self,
        cx: &LateContext<'tcx>,
        fn_kind: FnKind<'tcx>,
        _decl: &'tcx FnDecl<'tcx>,
        body: &'tcx Body<'tcx>,
        _span: Span,
        _def_id: LocalDefId,
    ) {
        if matches!(fn_kind, FnKind::Closure) {
            return;
        }
        let typeck = cx.typeck_results();
        for param in body.params {
            let ty::Tuple(elems) = typeck.pat_ty(param.pat).kind() else {
                continue;
            };
            let ref_count = elems.iter().filter(|elem| elem.is_ref()).count();
            if ref_count < 2
                || param.span.from_expansion()
                || is_in_test_code(cx, param.pat.hir_id)
            {
                continue;
            }
            emit_hir_lint(
                cx,
                TUPLE_REF_PARAMS,
                param.span,
                format!("function parameter is a tuple containing {ref_count} reference types"),
                Some(
                    "pass separate parameters or a named context struct instead of packing references in a tuple".into(),
                ),
            );
        }
    }

    fn check_expr(&mut self, cx: &LateContext<'tcx>, expr: &'tcx Expr<'tcx>) {
        if expr.span.from_expansion()
            || is_in_test_code(cx, expr.hir_id)
            || self.is_in_nan_allowed_module(cx, expr.hir_id)
        {
            return;
        }
        let ExprKind::Path(qpath) = &expr.kind else {
            return;
        };
        let Res::Def(DefKind::AssocConst, def_id) = cx.qpath_res(qpath, expr.hir_id) else {
            return;
        };
        if cx.tcx.item_name(def_id).as_str() != "NAN" {
            return;
        }
        let expr_ty = cx.typeck_results().expr_ty(expr);
        if expr_ty.is_floating_point() {
            emit_hir_lint(
                cx,
                NAN_SENTINEL,
                expr.span,
                format!("`{expr_ty}::NAN` sentinel is not allowed in production code"),
                Some(
                    "represent absence or invalidity with `Option` or an explicit enum instead of `NaN`".into(),
                ),
            );
        }
    }
}
