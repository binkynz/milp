use rustc_ast::Mutability;
use rustc_hir::def_id::LocalDefId;
use rustc_hir::intravisit::FnKind;
use rustc_hir::{Body, FnDecl, Item, ItemKind};
use rustc_lint::{LateContext, LateLintPass};
use rustc_lint_defs::{declare_lint, impl_lint_pass};
use rustc_middle::ty;
use rustc_span::Span;
use serde::Deserialize;

use crate::util::{emit_hir_lint, is_in_test_code, peel_option_box};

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
    /// looking through `Option` and `Box`.
    pub MUT_BORROW_BAG,
    Deny,
    "struct holds more `&mut` fields than the configured limit"
}

#[derive(Deserialize)]
#[serde(default)]
struct Config {
    max_mut_borrows: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self { max_mut_borrows: 3 }
    }
}

pub struct ApiHygiene {
    max_mut_borrows: usize,
}

impl ApiHygiene {
    pub fn from_config() -> Self {
        let config = dylint_linting::config_or_default::<Config>("api_hygiene");
        Self {
            max_mut_borrows: config.max_mut_borrows,
        }
    }
}

impl_lint_pass!(ApiHygiene => [MIXED_FIELD_VISIBILITY, TUPLE_REF_PARAMS, MUT_BORROW_BAG]);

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
        let mut_field_count = fields
            .iter()
            .filter(|field| {
                let ty = cx
                    .tcx
                    .type_of(field.def_id)
                    .instantiate_identity()
                    .skip_normalization();
                matches!(
                    peel_option_box(cx, ty).kind(),
                    ty::Ref(_, _, Mutability::Mut)
                )
            })
            .count();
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
}
