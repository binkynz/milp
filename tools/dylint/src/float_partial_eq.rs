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

declare_lint! {
    /// Rejects `#[derive(PartialOrd)]` on types containing raw floating-point fields.
    pub DERIVED_FLOAT_PARTIAL_ORD,
    Deny,
    "deriving `PartialOrd` on a type with raw floating-point fields uses `partial_cmp` instead of `total_cmp` or `FiniteF64`"
}

declare_lint_pass!(DerivedFloatPartialEq => [DERIVED_FLOAT_PARTIAL_EQ, DERIVED_FLOAT_PARTIAL_ORD]);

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
        if !cx.tcx.is_automatically_derived(def_id) || is_in_test_code(cx, item.hir_id()) {
            return;
        }
        let trait_def_id = of_trait.trait_ref.trait_def_id();
        let lang = cx.tcx.lang_items();
        let (lint, trait_name, behavior) = if trait_def_id == lang.eq_trait() {
            (DERIVED_FLOAT_PARTIAL_EQ, "PartialEq", "compares raw float field `{field_name}: {field_ty}` using IEEE equality")
        } else if trait_def_id == lang.partial_ord_trait() {
            (DERIVED_FLOAT_PARTIAL_ORD, "PartialOrd", "orders raw float field `{field_name}: {field_ty}` using `partial_cmp`")
        } else {
            return;
        };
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
            let detail = behavior
                .replace("{field_name}", field_name.as_str())
                .replace("{field_ty}", &field_ty.to_string());
            emit_hir_lint(
                cx,
                lint,
                cx.tcx.def_span(adt_def.did()),
                format!("`#[derive({trait_name})]` on `{adt_name}` {detail}"),
                Some(format!(
                    "use `FiniteF64` for comparable fields, implement `{trait_name}` via `total_cmp`, or drop `#[derive({trait_name})]`"
                )),
            );
        }
    }
}
