use std::collections::{BTreeMap, BTreeSet};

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

declare_lint! {
    /// Rejects free functions whose non-error local types and traits all come from a single
    /// unrelated module (outside `milp-exact` and `milp-core::util`).
    pub ORPHAN_FREE_FN,
    Deny,
    "free function signature references only types from another module"
}

declare_lint_pass!(ForeignFreeFn => [FOREIGN_FREE_FN, ORPHAN_FREE_FN]);

fn collect_local_from_ty<'tcx>(
    cx: &LateContext<'tcx>,
    ty: Ty<'tcx>,
    visited: &mut BTreeSet<DefPathHash>,
    locals: &mut BTreeMap<DefPathHash, DefId>,
) {
    for arg in ty.walk() {
        let GenericArgKind::Type(inner) = arg.kind() else {
            continue;
        };
        match *inner.kind() {
            ty::Adt(adt_def, _) if adt_def.did().is_local() => {
                locals.insert(cx.tcx.def_path_hash(adt_def.did()), adt_def.did());
            }
            ty::Foreign(def_id) if def_id.is_local() => {
                locals.insert(cx.tcx.def_path_hash(def_id), def_id);
            }
            ty::Dynamic(preds, ..) => {
                for pred in preds {
                    let def_id = match pred.skip_binder() {
                        ty::ExistentialPredicate::Trait(t) => t.def_id,
                        ty::ExistentialPredicate::Projection(p) => p.def_id,
                        ty::ExistentialPredicate::AutoTrait(id) => id,
                    };
                    if def_id.is_local() {
                        locals.insert(cx.tcx.def_path_hash(def_id), def_id);
                    }
                }
            }
            ty::Alias(_, alias_ty) => {
                if let Some(def_id) = alias_ty.kind.try_to_opaque()
                    && visited.insert(cx.tcx.def_path_hash(def_id))
                {
                    for (clause, _) in cx.tcx.explicit_item_bounds(def_id).skip_binder() {
                        collect_local_from_clause(cx, *clause, visited, locals);
                    }
                }
            }
            _ => {}
        }
    }
}

fn collect_local_from_clause<'tcx>(
    cx: &LateContext<'tcx>,
    clause: ty::Clause<'tcx>,
    visited: &mut BTreeSet<DefPathHash>,
    locals: &mut BTreeMap<DefPathHash, DefId>,
) {
    match clause.kind().skip_binder() {
        ClauseKind::Trait(pred) => {
            if pred.def_id().is_local() {
                locals.insert(cx.tcx.def_path_hash(pred.def_id()), pred.def_id());
            }
            for ty in pred.trait_ref.args.types() {
                collect_local_from_ty(cx, ty, visited, locals);
            }
        }
        ClauseKind::Projection(pred) => {
            let trait_id = pred.projection_term.trait_def_id(cx.tcx);
            if trait_id.is_local() {
                locals.insert(cx.tcx.def_path_hash(trait_id), trait_id);
            }
            for ty in pred.projection_term.args.types() {
                collect_local_from_ty(cx, ty, visited, locals);
            }
        }
        _ => {}
    }
}

fn is_error_type(cx: &LateContext<'_>, def_id: DefId) -> bool {
    let name = cx.tcx.item_name(def_id);
    let text = name.as_str();
    text == "Error" || text.ends_with("Error")
}

fn is_cohesive_module(fn_mod: &[String], ty_mod: &[String]) -> bool {
    fn_mod == ty_mod || fn_mod.starts_with(ty_mod) || ty_mod.starts_with(fn_mod)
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

fn collect_non_error_locals<'tcx>(
    cx: &LateContext<'tcx>,
    def_id: DefId,
    fn_sig: ty::FnSig<'tcx>,
) -> Vec<DefId> {
    let mut visited = BTreeSet::new();
    let mut locals = BTreeMap::new();
    for ty in fn_sig.inputs_and_output {
        collect_local_from_ty(cx, ty, &mut visited, &mut locals);
    }
    for (clause, _) in cx.tcx.clauses_of(def_id).clauses {
        collect_local_from_clause(cx, *clause, &mut visited, &mut locals);
    }
    locals
        .into_values()
        .filter(|&local_id| !is_error_type(cx, local_id))
        .collect()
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
        let fn_sig = cx.tcx.fn_sig(def_id).instantiate_identity().skip_binder();
        let non_error_locals = collect_non_error_locals(cx, def_id, fn_sig);
        if non_error_locals.is_empty() {
            emit_hir_lint(
                cx,
                FOREIGN_FREE_FN,
                item.span,
                format!(
                    "free function `{ident}` references no non-error type or trait defined in this crate"
                ),
                Some(
                    "prefer stdlib methods, move onto the owning type's `impl`, or place shared primitives in `milp-exact` or `milp-core::util`".into(),
                ),
            );
            return;
        }
        let fn_mod = def_path_segments(
            cx,
            cx.tcx
                .parent_module_from_def_id(item.owner_id.def_id)
                .to_def_id(),
        );
        let mut foreign_mods: BTreeSet<Vec<String>> = BTreeSet::new();
        for local_id in non_error_locals {
            let ty_mod = def_path_segments(
                cx,
                cx.tcx
                    .parent_module_from_def_id(local_id.expect_local())
                    .to_def_id(),
            );
            if is_cohesive_module(&fn_mod, &ty_mod) {
                return;
            }
            foreign_mods.insert(ty_mod);
        }
        if foreign_mods.len() == 1
            && let Some(target_mod) = foreign_mods.into_iter().next()
        {
            let target_label = if target_mod.is_empty() {
                "crate".to_owned()
            } else {
                target_mod.join("::")
            };
            emit_hir_lint(
                cx,
                ORPHAN_FREE_FN,
                item.span,
                format!(
                    "free function `{ident}` references only local types from `{target_label}`"
                ),
                Some(format!(
                    "move this function onto the owning type's `impl` or into module `{target_label}`"
                )),
            );
        }
    }
}
