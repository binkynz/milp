use rustc_hir::def_id::DefId;
use rustc_hir::{Item, ItemKind};
use rustc_lint::{LateContext, LateLintPass};
use rustc_lint_defs::{declare_lint, declare_lint_pass};
use rustc_middle::ty::{self, AdtDef, GenericArgs, Ty};

use crate::util::{emit_hir_lint, is_in_test_code, peel_option_box};

declare_lint! {
    /// Rejects structs that mix two or more scratch buffers with domain/model borrows or state.
    pub MIXED_SCRATCH_OWNER,
    Deny,
    "struct mixes 2 or more scratch fields with domain or model borrows"
}

declare_lint_pass!(MixedScratchOwner => [MIXED_SCRATCH_OWNER]);

const SCRATCH_TYPES: &[&str] = &[
    "Scattered",
    "BitSet",
    "Worklist",
    "SolveScratch",
    "DfsScratch",
    "EtaElimScratch",
];
const BORROW_OWNER_TYPES: &[&str] = &[
    "Model",
    "SimplexCore",
    "WorkingView",
    "ScaledLp",
    "Scaling",
    "StandardForm",
];
const STATE_OWNER_TYPES: &[&str] = &[
    "Factorization",
    "State",
    "NormalFactor",
    "Basis",
    "Iterate",
    "Partition",
];

fn private_local_struct<'tcx>(
    cx: &LateContext<'tcx>,
    ty: Ty<'tcx>,
    owner_def_id: DefId,
) -> Option<(AdtDef<'tcx>, GenericArgs<'tcx>)> {
    let peeled = peel_option_box(cx, ty);
    let ty::Adt(adt_def, args) = *peeled.kind() else {
        return None;
    };
    if adt_def.did().is_local()
        && adt_def.did() != owner_def_id
        && adt_def.is_struct()
        && !cx.tcx.visibility(adt_def.did()).is_public()
    {
        Some((adt_def, args))
    } else {
        None
    }
}

fn is_scratch_field<'tcx>(cx: &LateContext<'tcx>, ty: Ty<'tcx>) -> bool {
    let peeled = peel_option_box(cx, ty).peel_refs();
    let ty::Adt(adt_def, _) = *peeled.kind() else {
        return false;
    };
    SCRATCH_TYPES.contains(&cx.tcx.item_name(adt_def.did()).as_str())
}

fn is_owner_field<'tcx>(cx: &LateContext<'tcx>, ty: Ty<'tcx>) -> bool {
    let unwrapped = peel_option_box(cx, ty);
    let (is_ref, inner) = match *unwrapped.kind() {
        ty::Ref(_, target, _) => (true, target),
        _ => (false, unwrapped),
    };
    let ty::Adt(adt_def, _) = *inner.kind() else {
        return false;
    };
    let item_name = cx.tcx.item_name(adt_def.did());
    let name = item_name.as_str();
    STATE_OWNER_TYPES.contains(&name) || (is_ref && BORROW_OWNER_TYPES.contains(&name))
}

impl<'tcx> LateLintPass<'tcx> for MixedScratchOwner {
    fn check_item(&mut self, cx: &LateContext<'tcx>, item: &'tcx Item<'tcx>) {
        let ItemKind::Struct(ident, _generics, variant_data) = item.kind else {
            return;
        };
        if item.span.from_expansion() || is_in_test_code(cx, item.hir_id()) {
            return;
        }
        let owner_def_id = item.owner_id.to_def_id();
        let mut scratch_count = 0usize;
        let mut has_owner = false;
        for field in variant_data.fields() {
            let ty = cx
                .tcx
                .type_of(field.def_id)
                .instantiate_identity()
                .skip_normalization();
            let field_is_scratch = is_scratch_field(cx, ty);
            let field_is_owner = is_owner_field(cx, ty);
            if field_is_scratch {
                scratch_count += 1;
            }
            if field_is_owner {
                has_owner = true;
            }
            if !field_is_scratch
                && !field_is_owner
                && let Some((inner_adt, args)) = private_local_struct(cx, ty, owner_def_id)
            {
                for inner_field in inner_adt.all_fields() {
                    let inner_ty = cx
                        .tcx
                        .type_of(inner_field.did)
                        .instantiate(cx.tcx, args)
                        .skip_normalization();
                    if is_scratch_field(cx, inner_ty) {
                        scratch_count += 1;
                    }
                    if is_owner_field(cx, inner_ty) {
                        has_owner = true;
                    }
                }
            }
        }
        if scratch_count >= 2 && has_owner {
            emit_hir_lint(
                cx,
                MIXED_SCRATCH_OWNER,
                item.span,
                format!(
                    "struct `{ident}` mixes {scratch_count} scratch fields with domain/model state or borrows"
                ),
                Some(
                    "move reusable scratch buffers into a dedicated scratch struct separate from model or solver state".into(),
                ),
            );
        }
    }
}
