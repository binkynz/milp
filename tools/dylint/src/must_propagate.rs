use std::collections::BTreeSet;

use rustc_hir::def_id::{DefId, DefPathHash};
use rustc_hir::{Expr, ExprKind, HirId, LocalSource, PatKind, Stmt, StmtKind};
use rustc_lint::{LateContext, LateLintPass};
use rustc_lint_defs::{declare_lint, impl_lint_pass};
use rustc_middle::ty::{self, GenericArgKind, Ty};
use rustc_span::{Span, sym};
use serde::Deserialize;

use crate::util::{
    def_path_segments, emit_hir_lint, is_diagnostic_adt, is_in_test_code, is_result_ok_pat,
};

declare_lint! {
    /// Rejects discarding or defaulting a `Result<_, E>` whose error type transitively contains
    /// any configured must-propagate error path.
    pub SWALLOWED_MUST_PROPAGATE_ERROR,
    Deny,
    "swallowing a `Result` whose error type contains a configured must-propagate error"
}

declare_lint! {
    /// Rejects silently defaulting a `TryFrom`/`TryInto` conversion error or `TryFromIntError`.
    pub SWALLOWED_CONVERSION_ERROR,
    Deny,
    "silently defaulting a fallible conversion with `.unwrap_or*()` or `.map_or*()`"
}

const DEFAULT_METHODS: &[&str] = &[
    "unwrap_or",
    "unwrap_or_default",
    "unwrap_or_else",
    "map_or",
    "map_or_else",
];

#[derive(Default, Deserialize)]
#[serde(default)]
struct Config {
    error_types: Vec<String>,
    check_try_conversions: bool,
}

struct ErrorPath {
    crate_name: String,
    segments: Vec<String>,
}

impl ErrorPath {
    fn parse(raw: &str) -> Self {
        let mut parts = raw.split("::").filter(|s| !s.is_empty());
        let crate_name = parts.next().unwrap_or_else(|| {
            panic!("invalid `[must_propagate].error_types` entry `{raw}`: expected `crate::path::Type`")
        });
        let segments: Vec<String> = parts.map(str::to_owned).collect();
        assert!(
            !segments.is_empty(),
            "invalid `[must_propagate].error_types` entry `{raw}`: expected `crate::path::Type`"
        );
        Self {
            crate_name: crate_name.to_owned(),
            segments,
        }
    }

    fn matches(&self, cx: &LateContext<'_>, def_id: DefId) -> bool {
        cx.tcx.crate_name(def_id.krate).as_str() == self.crate_name
            && def_path_segments(cx, def_id) == self.segments
    }
}

pub struct MustPropagate {
    error_paths: Vec<ErrorPath>,
    check_try_conversions: bool,
}

impl MustPropagate {
    pub fn from_config() -> Self {
        let config = dylint_linting::config_or_default::<Config>("must_propagate");
        let error_paths = config
            .error_types
            .iter()
            .map(|raw| ErrorPath::parse(raw))
            .collect();
        Self {
            error_paths,
            check_try_conversions: config.check_try_conversions,
        }
    }

    fn normalize_ty<'tcx>(&self, cx: &LateContext<'tcx>, ty: Ty<'tcx>) -> Ty<'tcx> {
        cx.tcx
            .try_normalize_erasing_regions(cx.typing_env(), ty::Unnormalized::new(ty))
            .unwrap_or(ty)
    }

    /// Returns `true` if `ty` mentions a configured must-propagate error in its type structure
    /// or, transitively, in the fields of any type it mentions.
    ///
    /// `Ty::walk` covers references, tuples, arrays, slices, and generic arguments. Only field
    /// descent is guarded by `visited`, so `Wrapper<Fatal>` is still found after `Wrapper<Other>`.
    fn contains_configured_error<'tcx>(
        &self,
        cx: &LateContext<'tcx>,
        ty: Ty<'tcx>,
        visited: &mut BTreeSet<DefPathHash>,
    ) -> bool {
        let ty = self.normalize_ty(cx, ty);
        ty.walk().any(|arg| {
            let GenericArgKind::Type(inner) = arg.kind() else {
                return false;
            };
            let inner = self.normalize_ty(cx, inner);
            let ty::Adt(adt_def, args) = *inner.kind() else {
                return false;
            };
            if self.error_paths.iter().any(|path| path.matches(cx, adt_def.did())) {
                return true;
            }
            visited.insert(cx.tcx.def_path_hash(adt_def.did()))
                && adt_def.all_fields().any(|field| {
                    let field_ty = cx
                        .tcx
                        .type_of(field.did)
                        .instantiate(cx.tcx, args)
                        .skip_normalization();
                    self.contains_configured_error(cx, field_ty, visited)
                })
        })
    }

    fn is_must_propagate_result<'tcx>(&self, cx: &LateContext<'tcx>, ty: Ty<'tcx>) -> bool {
        if self.error_paths.is_empty() {
            return false;
        }
        let ty::Adt(adt_def, args) = *ty.peel_refs().kind() else {
            return false;
        };
        is_diagnostic_adt(cx, adt_def, sym::Result)
            && self.contains_configured_error(cx, args.type_at(1), &mut BTreeSet::new())
    }

    fn check_swallow_method<'tcx>(
        &self,
        cx: &LateContext<'tcx>,
        expr: &'tcx Expr<'tcx>,
        method: &str,
        receiver: &'tcx Expr<'tcx>,
        is_ufcs: bool,
    ) {
        let is_default_method = DEFAULT_METHODS.contains(&method);
        if method != "ok" && !is_default_method {
            return;
        }
        let prefix = if is_ufcs { "Result::" } else { "." };
        let recv_ty = cx.typeck_results().expr_ty(receiver);
        if self.is_must_propagate_result(cx, recv_ty) {
            emit_hir_lint(
                cx,
                SWALLOWED_MUST_PROPAGATE_ERROR,
                expr.span,
                format!("`{prefix}{method}()` swallows a must-propagate error in `{recv_ty}`"),
                Some("propagate the error with `?` or handle it explicitly".into()),
            );
            return;
        }
        if !self.check_try_conversions || !is_default_method {
            return;
        }
        if is_fallible_try_conversion(cx, receiver, recv_ty) {
            emit_hir_lint(
                cx,
                SWALLOWED_CONVERSION_ERROR,
                expr.span,
                format!(
                    "`{prefix}{method}()` silently discards a fallible conversion error in `{recv_ty}`"
                ),
                Some(
                    "propagate the error with `?`, return a `Result`/`Option` via `.ok()`, or use a lossless/checked conversion helper".into(),
                ),
            );
            return;
        }
        if let Some(inner) = unwrap_ok_call(cx, receiver) {
            let inner_ty = cx.typeck_results().expr_ty(inner);
            if is_fallible_try_conversion(cx, inner, inner_ty) {
                emit_hir_lint(
                    cx,
                    SWALLOWED_CONVERSION_ERROR,
                    expr.span,
                    format!(
                        "`.ok().{method}()` silently discards a fallible conversion error in `{inner_ty}`"
                    ),
                    Some(
                        "propagate the error with `?`, return an `Option`, or use a lossless/checked conversion helper".into(),
                    ),
                );
            }
        }
    }

    fn check_let_ok<'tcx>(
        &self,
        cx: &LateContext<'tcx>,
        expr: &'tcx Expr<'tcx>,
        init: &'tcx Expr<'tcx>,
    ) {
        let init_ty = cx.typeck_results().expr_ty(init);
        if self.is_must_propagate_result(cx, init_ty) {
            emit_hir_lint(
                cx,
                SWALLOWED_MUST_PROPAGATE_ERROR,
                expr.span,
                format!("`let Ok(...)` swallows a must-propagate error in `{init_ty}`"),
                Some("propagate the error with `?` or handle it explicitly".into()),
            );
            return;
        }
        if self.check_try_conversions && is_fallible_try_conversion(cx, init, init_ty) {
            emit_hir_lint(
                cx,
                SWALLOWED_CONVERSION_ERROR,
                expr.span,
                format!(
                    "`let Ok(...)` silently discards a fallible conversion error in `{init_ty}`"
                ),
                Some(
                    "propagate the error with `?`, match explicitly on `Err`, or use a lossless/checked conversion helper".into(),
                ),
            );
        }
    }
}

impl_lint_pass!(MustPropagate => [SWALLOWED_MUST_PROPAGATE_ERROR, SWALLOWED_CONVERSION_ERROR]);

fn is_exempt(cx: &LateContext<'_>, span: Span, hir_id: HirId) -> bool {
    span.in_external_macro(cx.tcx.sess.source_map())
        || span.from_expansion()
        || is_in_test_code(cx, hir_id)
}

fn is_try_conversion_trait(cx: &LateContext<'_>, trait_def_id: DefId) -> bool {
    cx.tcx.get_diagnostic_item(sym::TryFrom) == Some(trait_def_id)
        || cx.tcx.get_diagnostic_item(sym::TryInto) == Some(trait_def_id)
}

fn is_infallible_result<'tcx>(cx: &LateContext<'tcx>, ty: Ty<'tcx>) -> bool {
    let ty::Adt(adt_def, args) = *ty.peel_refs().kind() else {
        return false;
    };
    if !is_diagnostic_adt(cx, adt_def, sym::Result) {
        return false;
    }
    let err_ty = args.type_at(1).peel_refs();
    if err_ty.is_never() {
        return true;
    }
    if let ty::Adt(err_adt, _) = *err_ty.kind() {
        let krate = cx.tcx.crate_name(err_adt.did().krate);
        return matches!(krate.as_str(), "core" | "std")
            && err_adt.is_enum()
            && err_adt.variants().is_empty()
            && def_path_segments(cx, err_adt.did())
                .last()
                .is_some_and(|seg| seg == "Infallible");
    }
    false
}

fn is_try_conversion_expr<'tcx>(cx: &LateContext<'tcx>, expr: &'tcx Expr<'tcx>) -> bool {
    let expr = expr.peel_blocks().peel_drop_temps();
    let typeck = cx.typeck_results();
    let def_id = match expr.kind {
        ExprKind::Call(callee, _) => match typeck.expr_ty_opt(callee).map(Ty::kind) {
            Some(ty::FnDef(def_id, _)) => *def_id,
            _ => return false,
        },
        ExprKind::MethodCall(..) => {
            let Some(def_id) = typeck.type_dependent_def_id(expr.hir_id) else {
                return false;
            };
            def_id
        }
        _ => return false,
    };
    cx.tcx
        .trait_of_assoc(def_id)
        .is_some_and(|trait_id| is_try_conversion_trait(cx, trait_id))
}

fn is_try_from_int_result<'tcx>(cx: &LateContext<'tcx>, ty: Ty<'tcx>) -> bool {
    let ty::Adt(adt_def, args) = *ty.peel_refs().kind() else {
        return false;
    };
    if !is_diagnostic_adt(cx, adt_def, sym::Result) {
        return false;
    }
    let ty::Adt(err_adt, _) = *args.type_at(1).peel_refs().kind() else {
        return false;
    };
    let krate = cx.tcx.crate_name(err_adt.did().krate);
    matches!(krate.as_str(), "core" | "std")
        && def_path_segments(cx, err_adt.did())
            .last()
            .is_some_and(|seg| seg == "TryFromIntError")
}

fn is_fallible_try_conversion<'tcx>(
    cx: &LateContext<'tcx>,
    expr: &'tcx Expr<'tcx>,
    ty: Ty<'tcx>,
) -> bool {
    !is_infallible_result(cx, ty)
        && (is_try_conversion_expr(cx, expr) || is_try_from_int_result(cx, ty))
}

fn result_method_name<'tcx>(
    cx: &LateContext<'tcx>,
    callee: &'tcx Expr<'tcx>,
) -> Option<&'static str> {
    let ty::FnDef(def_id, _) = *cx.typeck_results().expr_ty_opt(callee)?.kind() else {
        return None;
    };
    let impl_id = cx.tcx.impl_of_assoc(def_id)?;
    let self_ty = cx
        .tcx
        .type_of(impl_id)
        .instantiate_identity()
        .skip_normalization();
    let ty::Adt(adt_def, _) = *self_ty.kind() else {
        return None;
    };
    if !is_diagnostic_adt(cx, adt_def, sym::Result) {
        return None;
    }
    let name = cx.tcx.item_name(def_id);
    let name_str = name.as_str();
    if name_str == "ok" {
        return Some("ok");
    }
    DEFAULT_METHODS.iter().copied().find(|&m| m == name_str)
}

fn unwrap_ok_call<'tcx>(cx: &LateContext<'tcx>, expr: &'tcx Expr<'tcx>) -> Option<&'tcx Expr<'tcx>> {
    let expr = expr.peel_blocks().peel_drop_temps();
    match expr.kind {
        ExprKind::MethodCall(seg, inner, [], _) if seg.ident.name.as_str() == "ok" => Some(inner),
        ExprKind::Call(callee, [inner]) if result_method_name(cx, callee) == Some("ok") => {
            Some(inner)
        }
        _ => None,
    }
}

impl<'tcx> LateLintPass<'tcx> for MustPropagate {
    fn check_expr(&mut self, cx: &LateContext<'tcx>, expr: &'tcx Expr<'tcx>) {
        if self.error_paths.is_empty() && !self.check_try_conversions {
            return;
        }
        match expr.kind {
            ExprKind::MethodCall(seg, receiver, _args, _span) => {
                if !is_exempt(cx, expr.span, expr.hir_id) {
                    self.check_swallow_method(cx, expr, seg.ident.name.as_str(), receiver, false);
                }
            }
            ExprKind::Call(callee, args) => {
                if !is_exempt(cx, expr.span, expr.hir_id)
                    && let Some(receiver) = args.first()
                    && let Some(method) = result_method_name(cx, callee)
                {
                    self.check_swallow_method(cx, expr, method, receiver, true);
                }
            }
            ExprKind::Let(let_expr) => {
                if !is_exempt(cx, expr.span, expr.hir_id) && is_result_ok_pat(cx, let_expr.pat) {
                    self.check_let_ok(cx, expr, let_expr.init);
                }
            }
            _ => {}
        }
    }

    fn check_stmt(&mut self, cx: &LateContext<'tcx>, stmt: &'tcx Stmt<'tcx>) {
        if self.error_paths.is_empty() && !self.check_try_conversions {
            return;
        }
        let StmtKind::Let(local) = stmt.kind else {
            return;
        };
        if !matches!(local.pat.kind, PatKind::Wild) || is_exempt(cx, stmt.span, stmt.hir_id) {
            return;
        }
        let Some(init) = local.init else {
            return;
        };
        let label = if matches!(local.source, LocalSource::AssignDesugar) {
            "`_ = ...`"
        } else {
            "`let _ = ...`"
        };
        let init_ty = cx.typeck_results().expr_ty(init);
        if self.is_must_propagate_result(cx, init_ty) {
            emit_hir_lint(
                cx,
                SWALLOWED_MUST_PROPAGATE_ERROR,
                stmt.span,
                format!("{label} swallows a must-propagate error in `{init_ty}`"),
                Some("propagate the error with `?` or handle it explicitly".into()),
            );
        } else if self.check_try_conversions && is_fallible_try_conversion(cx, init, init_ty) {
            emit_hir_lint(
                cx,
                SWALLOWED_CONVERSION_ERROR,
                stmt.span,
                format!("{label} silently discards a fallible conversion error in `{init_ty}`"),
                Some(
                    "propagate the error with `?`, match explicitly on `Err`, or use a lossless/checked conversion helper".into(),
                ),
            );
        }
    }
}
