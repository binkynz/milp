use std::collections::BTreeMap;

use rustc_ast::LitKind;
use rustc_hir::def::{DefKind, Res};
use rustc_hir::def_id::{DefId, LOCAL_CRATE};
use rustc_hir::{
    AssignOpKind, BinOpKind, Expr, ExprKind, HirId, ImplItem, ImplItemKind, Item, ItemKind,
    TraitItem, TraitItemKind, UnOp,
};
use rustc_lint::{LateContext, LateLintPass};
use rustc_lint_defs::{declare_lint, impl_lint_pass};
use rustc_middle::ty;
use rustc_span::Span;
use serde::Deserialize;

use crate::util::{
    contains_raw_float, def_path_segments, emit_hir_lint, is_in_test_code, matches_module_prefix,
};

declare_lint! {
    /// Rejects raw float literals, floating-point arithmetic, and defining/calling/referencing
    /// float-returning functions outside exempt top-level submodules of configured crates.
    pub NO_FLOAT_IN_EXACT_ZONE,
    Deny,
    "floating-point literal, arithmetic, or float-returning function outside exempt modules"
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Config {
    crates: BTreeMap<String, Vec<String>>,
}

pub struct NoFloatInExactZone {
    config: Config,
}

impl NoFloatInExactZone {
    pub fn from_config() -> Self {
        let config = dylint_linting::config_or_default::<Config>("no_float_zone");
        Self { config }
    }

    fn exempt_modules(&self, cx: &LateContext<'_>) -> Option<&[String]> {
        let name = cx.tcx.crate_name(LOCAL_CRATE);
        self.config.crates.get(name.as_str()).map(Vec::as_slice)
    }

    fn is_in_exempt_module(&self, cx: &LateContext<'_>, hir_id: HirId, exempt: &[String]) -> bool {
        let mod_id = cx.tcx.parent_module(hir_id).to_def_id();
        let segs = def_path_segments(cx, mod_id);
        let refs: Vec<&str> = segs.iter().map(String::as_str).collect();
        matches_module_prefix(&refs, exempt)
    }

    fn check_exempt<'a>(&'a self, cx: &LateContext<'_>, span: Span, hir_id: HirId) -> Option<&'a [String]> {
        let exempt = self.exempt_modules(cx)?;
        if span.from_expansion()
            || is_in_test_code(cx, hir_id)
            || self.is_in_exempt_module(cx, hir_id, exempt)
        {
            return None;
        }
        Some(exempt)
    }

    fn help_text(exempt: &[String]) -> String {
        if exempt.is_empty() {
            "keep floating-point operations out of this crate".into()
        } else {
            format!(
                "keep floating-point operations confined to exempt modules: {}",
                exempt.join(", ")
            )
        }
    }

    fn check_fn_def_output(
        &self,
        cx: &LateContext<'_>,
        def_id: DefId,
        span: Span,
        hir_id: HirId,
        label: &str,
    ) {
        let Some(exempt) = self.check_exempt(cx, span, hir_id) else {
            return;
        };
        let output_ty = cx
            .tcx
            .fn_sig(def_id)
            .instantiate_identity()
            .skip_binder()
            .output();
        if contains_raw_float(output_ty) {
            emit_hir_lint(
                cx,
                NO_FLOAT_IN_EXACT_ZONE,
                span,
                format!("{label} returns floating-point type `{output_ty}` outside exempt modules"),
                Some(Self::help_text(exempt)),
            );
        }
    }
}

impl_lint_pass!(NoFloatInExactZone => [NO_FLOAT_IN_EXACT_ZONE]);

fn is_float_arith_op(op: BinOpKind) -> bool {
    matches!(
        op,
        BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul | BinOpKind::Div | BinOpKind::Rem
    )
}

fn is_float_cmp_op(op: BinOpKind) -> bool {
    matches!(
        op,
        BinOpKind::Eq
            | BinOpKind::Ne
            | BinOpKind::Lt
            | BinOpKind::Le
            | BinOpKind::Gt
            | BinOpKind::Ge
    )
}

fn is_float_assign_op(op: AssignOpKind) -> bool {
    matches!(
        op,
        AssignOpKind::AddAssign
            | AssignOpKind::SubAssign
            | AssignOpKind::MulAssign
            | AssignOpKind::DivAssign
            | AssignOpKind::RemAssign
    )
}

fn check_float_bin_operands<'tcx>(
    cx: &LateContext<'tcx>,
    span: Span,
    lhs: &'tcx Expr<'tcx>,
    rhs: &'tcx Expr<'tcx>,
    message: &str,
    exempt: &[String],
) {
    let typeck = cx.typeck_results();
    if typeck.expr_ty(lhs).peel_refs().is_floating_point()
        || typeck.expr_ty(rhs).peel_refs().is_floating_point()
    {
        emit_hir_lint(
            cx,
            NO_FLOAT_IN_EXACT_ZONE,
            span,
            message,
            Some(NoFloatInExactZone::help_text(exempt)),
        );
    }
}

impl<'tcx> LateLintPass<'tcx> for NoFloatInExactZone {
    fn check_item(&mut self, cx: &LateContext<'tcx>, item: &'tcx Item<'tcx>) {
        let ItemKind::Fn { ident, .. } = item.kind else {
            return;
        };
        self.check_fn_def_output(
            cx,
            item.owner_id.to_def_id(),
            ident.span,
            item.hir_id(),
            &format!("function `{ident}`"),
        );
    }

    fn check_impl_item(&mut self, cx: &LateContext<'tcx>, item: &'tcx ImplItem<'tcx>) {
        if !matches!(item.kind, ImplItemKind::Fn(..)) {
            return;
        }
        self.check_fn_def_output(
            cx,
            item.owner_id.to_def_id(),
            item.ident.span,
            item.hir_id(),
            &format!("method `{}`", item.ident),
        );
    }

    fn check_trait_item(&mut self, cx: &LateContext<'tcx>, item: &'tcx TraitItem<'tcx>) {
        if !matches!(item.kind, TraitItemKind::Fn(..)) {
            return;
        }
        self.check_fn_def_output(
            cx,
            item.owner_id.to_def_id(),
            item.ident.span,
            item.hir_id(),
            &format!("trait method `{}`", item.ident),
        );
    }

    fn check_expr(&mut self, cx: &LateContext<'tcx>, expr: &'tcx Expr<'tcx>) {
        let Some(exempt) = self.check_exempt(cx, expr.span, expr.hir_id) else {
            return;
        };
        match expr.kind {
            ExprKind::Lit(lit) if matches!(lit.node, LitKind::Float(..)) => {
                emit_hir_lint(
                    cx,
                    NO_FLOAT_IN_EXACT_ZONE,
                    expr.span,
                    "raw floating-point literal is not allowed outside exempt modules",
                    Some(Self::help_text(exempt)),
                );
            }
            ExprKind::Cast(..) => {
                let target_ty = cx.typeck_results().expr_ty(expr);
                if target_ty.peel_refs().is_floating_point() {
                    emit_hir_lint(
                        cx,
                        NO_FLOAT_IN_EXACT_ZONE,
                        expr.span,
                        format!("casting to floating-point type `{target_ty}` is not allowed outside exempt modules"),
                        Some(Self::help_text(exempt)),
                    );
                }
            }
            ExprKind::Closure(_) => {
                if let ty::Closure(_, args) = *cx.typeck_results().expr_ty(expr).kind() {
                    let output_ty = args.as_closure().sig().output().skip_binder();
                    if contains_raw_float(output_ty) {
                        emit_hir_lint(
                            cx,
                            NO_FLOAT_IN_EXACT_ZONE,
                            expr.span,
                            format!(
                                "closure returns floating-point type `{output_ty}` outside exempt modules"
                            ),
                            Some(Self::help_text(exempt)),
                        );
                    }
                }
            }
            ExprKind::Call(callee, _) => {
                let is_direct_fn = matches!(
                    callee.kind,
                    ExprKind::Path(ref qpath)
                        if matches!(
                            cx.qpath_res(qpath, callee.hir_id),
                            Res::Def(DefKind::Fn | DefKind::AssocFn, _)
                        )
                );
                if !is_direct_fn {
                    let output_ty = cx.typeck_results().expr_ty(expr);
                    if contains_raw_float(output_ty) {
                        emit_hir_lint(
                            cx,
                            NO_FLOAT_IN_EXACT_ZONE,
                            expr.span,
                            format!(
                                "indirect call returns floating-point type `{output_ty}` outside exempt modules"
                            ),
                            Some(Self::help_text(exempt)),
                        );
                    }
                }
            }
            ExprKind::MethodCall(seg, ..) => {
                let output_ty = cx.typeck_results().expr_ty(expr);
                if contains_raw_float(output_ty) {
                    emit_hir_lint(
                        cx,
                        NO_FLOAT_IN_EXACT_ZONE,
                        expr.span,
                        format!(
                            "calling `{}` returns floating-point type `{output_ty}` outside exempt modules",
                            seg.ident
                        ),
                        Some(Self::help_text(exempt)),
                    );
                }
            }
            ExprKind::Path(qpath) => match cx.qpath_res(&qpath, expr.hir_id) {
                Res::Def(DefKind::Fn | DefKind::AssocFn, def_id) => {
                    let expr_ty = cx.typeck_results().expr_ty(expr);
                    let output_ty = if let ty::FnDef(id, args) = *expr_ty.kind() {
                        cx.tcx
                            .fn_sig(id)
                            .instantiate(cx.tcx, args.skip_binder())
                            .skip_binder()
                            .output()
                    } else {
                        cx.tcx
                            .fn_sig(def_id)
                            .instantiate_identity()
                            .skip_binder()
                            .output()
                    };
                    if contains_raw_float(output_ty) {
                        emit_hir_lint(
                            cx,
                            NO_FLOAT_IN_EXACT_ZONE,
                            expr.span,
                            format!(
                                "referencing `{}` with floating-point return type `{output_ty}` is not allowed outside exempt modules",
                                cx.tcx.item_name(def_id)
                            ),
                            Some(Self::help_text(exempt)),
                        );
                    }
                }
                Res::Def(DefKind::Const | DefKind::AssocConst, def_id) => {
                    let const_ty = cx.typeck_results().expr_ty(expr);
                    if contains_raw_float(const_ty) {
                        emit_hir_lint(
                            cx,
                            NO_FLOAT_IN_EXACT_ZONE,
                            expr.span,
                            format!(
                                "referencing floating-point constant `{}` of type `{const_ty}` is not allowed outside exempt modules",
                                cx.tcx.item_name(def_id)
                            ),
                            Some(Self::help_text(exempt)),
                        );
                    }
                }
                _ => {}
            },
            ExprKind::Binary(op, lhs, rhs) if is_float_arith_op(op.node) => {
                check_float_bin_operands(
                    cx,
                    expr.span,
                    lhs,
                    rhs,
                    "floating-point arithmetic is not allowed outside exempt modules",
                    exempt,
                );
            }
            ExprKind::Binary(op, lhs, rhs) if is_float_cmp_op(op.node) => {
                check_float_bin_operands(
                    cx,
                    expr.span,
                    lhs,
                    rhs,
                    "floating-point comparison is not allowed outside exempt modules",
                    exempt,
                );
            }
            ExprKind::AssignOp(op, lhs, rhs) if is_float_assign_op(op.node) => {
                check_float_bin_operands(
                    cx,
                    expr.span,
                    lhs,
                    rhs,
                    "floating-point arithmetic is not allowed outside exempt modules",
                    exempt,
                );
            }
            ExprKind::Unary(UnOp::Neg, operand)
                if !matches!(operand.kind, ExprKind::Lit(_))
                    && cx
                        .typeck_results()
                        .expr_ty(operand)
                        .peel_refs()
                        .is_floating_point() =>
            {
                emit_hir_lint(
                    cx,
                    NO_FLOAT_IN_EXACT_ZONE,
                    expr.span,
                    "floating-point arithmetic is not allowed outside exempt modules",
                    Some(Self::help_text(exempt)),
                );
            }
            _ => {}
        }
    }
}
