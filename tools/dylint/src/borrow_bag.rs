use rustc_ast::Mutability;
use rustc_hir::{Item, ItemKind};
use rustc_lint::{LateContext, LateLintPass};
use rustc_lint_defs::{declare_lint, declare_lint_pass};
use rustc_middle::ty::{self, Ty};
use rustc_span::sym;

use crate::util::{emit_hir_lint, is_diagnostic_adt, is_in_test_code};

declare_lint! {
    /// Rejects structs that hold four or more `&mut` fields, looking through `Option` and `Box`.
    pub MUT_BORROW_BAG,
    Deny,
    "struct holds 4 or more `&mut` fields"
}

declare_lint_pass!(MutBorrowBag => [MUT_BORROW_BAG]);

/// Strips any nesting of `Option` and `Box` from `ty`.
fn peel_option_box<'tcx>(cx: &LateContext<'tcx>, mut ty: Ty<'tcx>) -> Ty<'tcx> {
    while let ty::Adt(adt_def, args) = *ty.kind()
        && (adt_def.is_box() || is_diagnostic_adt(cx, adt_def, sym::Option))
    {
        ty = args.type_at(0);
    }
    ty
}

impl<'tcx> LateLintPass<'tcx> for MutBorrowBag {
    fn check_item(&mut self, cx: &LateContext<'tcx>, item: &'tcx Item<'tcx>) {
        let ItemKind::Struct(ident, _generics, variant_data) = item.kind else {
            return;
        };
        if item.span.from_expansion() || is_in_test_code(cx, item.hir_id()) {
            return;
        }
        let mut_field_count = variant_data
            .fields()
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
        if mut_field_count >= 4 {
            emit_hir_lint(
                cx,
                MUT_BORROW_BAG,
                item.span,
                format!(
                    "struct `{ident}` holds {mut_field_count} `&mut` fields (limit is 3)"
                ),
                Some(
                    "group related mutable state into cohesive domain structs instead of bundling borrows".into(),
                ),
            );
        }
    }
}
