use rustc_hir::{Item, ItemKind};
use rustc_lint::{LateContext, LateLintPass};
use rustc_lint_defs::{declare_lint, declare_lint_pass};
use rustc_middle::ty::{self, GenericArgKind, Ty};

use crate::util::{emit_hir_lint, is_in_test_code};

declare_lint! {
    /// Rejects `#[derive(PartialEq)]` on types containing raw floating-point fields.
    pub DERIVED_FLOAT_PARTIAL_EQ,
    Deny,
    "deriving `PartialEq` on a type with raw floating-point fields uses IEEE equality instead of `total_cmp` or `FiniteF64`"
}

declare_lint_pass!(DerivedFloatPartialEq => [DERIVED_FLOAT_PARTIAL_EQ]);

fn contains_raw_float<'tcx>(ty: Ty<'tcx>) -> bool {
    ty.walk().any(|arg| {
        let GenericArgKind::Type(inner) = arg.kind() else {
            return false;
        };
        matches!(inner.kind(), ty::Float(_))
    })
}

impl<'tcx> LateLintPass<'tcx> for DerivedFloatPartialEq {
    fn check_item(&mut self, cx: &LateContext<'tcx>, item: &'tcx Item<'tcx>) {
        let ItemKind::Impl(impl_) = item.kind else {
            return;
        };
        let Some(of_trait) = impl_.of_trait else {
            return;
        };
        let def_id = item.owner_id.to_def_id();
        if !cx.tcx.is_automatically_derived(def_id)
            || of_trait.trait_ref.trait_def_id() != cx.tcx.lang_items().eq_trait()
            || is_in_test_code(cx, item.hir_id())
        {
            return;
        }
        let self_ty = cx
            .tcx
            .type_of(def_id)
            .instantiate_identity()
            .skip_normalization();
        let ty::Adt(adt_def, args) = *self_ty.kind() else {
            return;
        };
        if let Some(local_def_id) = adt_def.did().as_local()
            && is_in_test_code(cx, cx.tcx.local_def_id_to_hir_id(local_def_id))
        {
            return;
        }
        let offending = adt_def.all_fields().find_map(|field| {
            let field_ty = cx
                .tcx
                .type_of(field.did)
                .instantiate(cx.tcx, args)
                .skip_normalization();
            contains_raw_float(field_ty).then_some((field.name, field_ty))
        });
        if let Some((field_name, field_ty)) = offending {
            let adt_name = cx.tcx.item_name(adt_def.did());
            emit_hir_lint(
                cx,
                DERIVED_FLOAT_PARTIAL_EQ,
                cx.tcx.def_span(adt_def.did()),
                format!(
                    "`#[derive(PartialEq)]` on `{adt_name}` compares raw float field `{field_name}: {field_ty}` using IEEE equality"
                ),
                Some(
                    "use `FiniteF64` for comparable fields, implement `PartialEq` via `total_cmp`, or drop `#[derive(PartialEq)]`".into(),
                ),
            );
        }
    }
}
