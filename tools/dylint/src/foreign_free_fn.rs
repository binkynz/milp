use std::collections::BTreeSet;

use rustc_hir::def_id::{DefId, DefPathHash, LOCAL_CRATE};
use rustc_hir::{Item, ItemKind};
use rustc_lint::{LateContext, LateLintPass};
use rustc_lint_defs::{declare_lint, declare_lint_pass};
use rustc_middle::ty::{self, ClauseKind, GenericArgKind, Ty};
use rustc_span::sym;

use crate::util::{def_path_segments, emit_hir_lint, is_in_test_code};

declare_lint! {
    /// Rejects free functions whose signature and bounds reference zero types or traits defined in
    /// the current crate (outside `milp-exact` and `milp-core::util`).
    pub FOREIGN_FREE_FN,
    Deny,
    "free function signature references no type or trait defined in the current crate"
}

declare_lint_pass!(ForeignFreeFn => [FOREIGN_FREE_FN]);

fn ty_mentions_local<'tcx>(
    cx: &LateContext<'tcx>,
    ty: Ty<'tcx>,
    visited: &mut BTreeSet<DefPathHash>,
) -> bool {
    ty.walk().any(|arg| {
        let GenericArgKind::Type(inner) = arg.kind() else {
            return false;
        };
        match *inner.kind() {
            ty::Adt(adt_def, _) => adt_def.did().is_local(),
            ty::Foreign(def_id) => def_id.is_local(),
            ty::Dynamic(preds, ..) => preds.iter().any(|pred| match pred.skip_binder() {
                ty::ExistentialPredicate::Trait(t) => t.def_id.is_local(),
                ty::ExistentialPredicate::Projection(p) => p.def_id.is_local(),
                ty::ExistentialPredicate::AutoTrait(id) => id.is_local(),
            }),
            ty::Alias(_, alias_ty) => alias_ty.kind.try_to_opaque().is_some_and(|def_id| {
                visited.insert(cx.tcx.def_path_hash(def_id))
                    && cx
                        .tcx
                        .explicit_item_bounds(def_id)
                        .skip_binder()
                        .iter()
                        .any(|(clause, _)| clause_mentions_local(cx, *clause, visited))
            }),
            _ => false,
        }
    })
}

fn clause_mentions_local<'tcx>(
    cx: &LateContext<'tcx>,
    clause: ty::Clause<'tcx>,
    visited: &mut BTreeSet<DefPathHash>,
) -> bool {
    match clause.kind().skip_binder() {
        ClauseKind::Trait(pred) => {
            pred.def_id().is_local()
                || pred
                    .trait_ref
                    .args
                    .types()
                    .any(|ty| ty_mentions_local(cx, ty, visited))
        }
        ClauseKind::Projection(pred) => {
            pred.projection_term.trait_def_id(cx.tcx).is_local()
                || pred
                    .projection_term
                    .args
                    .types()
                    .any(|ty| ty_mentions_local(cx, ty, visited))
        }
        _ => false,
    }
}

fn is_exempt_location(cx: &LateContext<'_>, def_id: DefId) -> bool {
    let krate = cx.tcx.crate_name(LOCAL_CRATE);
    if krate.as_str() == "milp_exact" {
        return true;
    }
    krate.as_str() == "milp_core"
        && def_path_segments(cx, def_id)
            .first()
            .is_some_and(|seg| seg == "util")
}

impl<'tcx> LateLintPass<'tcx> for ForeignFreeFn {
    fn check_item(&mut self, cx: &LateContext<'tcx>, item: &'tcx Item<'tcx>) {
        let ItemKind::Fn { ident, sig, .. } = item.kind else {
            return;
        };
        if item.span.from_expansion()
            || ident.name == sym::main
            || sig.decl.inputs.is_empty()
            || is_in_test_code(cx, item.hir_id())
        {
            return;
        }
        let def_id = item.owner_id.to_def_id();
        if is_exempt_location(cx, def_id) {
            return;
        }
        let mut visited = BTreeSet::new();
        let fn_sig = cx.tcx.fn_sig(def_id).instantiate_identity().skip_binder();
        let has_local_sig = fn_sig
            .inputs_and_output
            .iter()
            .any(|ty| ty_mentions_local(cx, ty, &mut visited));
        let has_local_bound = cx
            .tcx
            .clauses_of(def_id)
            .clauses
            .iter()
            .any(|(clause, _)| clause_mentions_local(cx, *clause, &mut visited));
        if !has_local_sig && !has_local_bound {
            emit_hir_lint(
                cx,
                FOREIGN_FREE_FN,
                item.span,
                format!(
                    "free function `{ident}` references no type or trait defined in this crate"
                ),
                Some(
                    "prefer stdlib methods, move onto the owning type's `impl`, or place shared primitives in `milp-exact` or `milp-core::util`".into(),
                ),
            );
        }
    }
}
