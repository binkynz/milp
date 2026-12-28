use rustc_ast as ast;
use rustc_ast::visit::{self, Visitor};
use rustc_lint::{EarlyContext, EarlyLintPass};
use rustc_lint_defs::{declare_lint, declare_lint_pass};
use rustc_span::{Span, sym};

use crate::util::{
    ast_has_cfg_attr_dylint_suppression, ast_has_cfg_attr_not_test_suppression, ast_has_cfg_test,
    ast_has_cfg_test_gate, ast_has_test_attr, emit_ast_lint,
};

declare_lint! {
    /// Rejects `#[cfg(test)]` (and `#[cfg_attr(test|not(test), ...)]`) on production types or logic.
    pub CFG_TEST_IN_PROD,
    Deny,
    "`#[cfg(test)]` on struct field, enum variant, or statement/expression in production code"
}

declare_lint! {
    /// Rejects `#[cfg_attr(dylint_lib = "milp_dylint", expect|allow(...))]` suppressions.
    pub FORBID_DYLINT_SUPPRESSION,
    Deny,
    "`#[cfg_attr(dylint_lib = \"milp_dylint\", expect|allow(...))]` suppresses a workspace lint"
}

declare_lint_pass!(CfgTestInProd => [CFG_TEST_IN_PROD, FORBID_DYLINT_SUPPRESSION]);

const TYPE_HELP: &str = "keep production types identical in test and non-test profiles";
const LOGIC_HELP: &str = "move test-only logic into a `#[cfg(test)] mod` or `#[cfg(test)] fn`";
const NOT_TEST_HELP: &str =
    "fix the warning or dead code in production instead of suppressing it under `cfg_attr(not(test), ...)`";
const DYLINT_SUPPRESSION_HELP: &str =
    "fix the underlying structural violation instead of suppressing `milp_dylint`";
const CLIPPY_SUPPRESSION_HELP: &str =
    "refactor the type or function to satisfy the structural limit instead of suppressing the lint";
const FORBIDDEN_CLIPPY_SUPPRESSIONS: &[&str] = &[
    "too_many_arguments",
    "too_many_lines",
    "cognitive_complexity",
    "struct_excessive_bools",
];

fn collect_forbidden_clippy_suppressions(meta: &ast::MetaItem, out: &mut Vec<&'static str>) {
    if meta.has_name(sym::expect) || meta.has_name(sym::allow) {
        if let Some(items) = meta.meta_item_list() {
            for inner in items {
                let Some(sub) = inner.meta_item() else {
                    continue;
                };
                if sub.path.segments.len() == 2
                    && sub.path.segments[0].ident.name.as_str() == "clippy"
                    && let Some(&lint_name) = FORBIDDEN_CLIPPY_SUPPRESSIONS
                        .iter()
                        .find(|&&name| name == sub.path.segments[1].ident.name.as_str())
                {
                    out.push(lint_name);
                }
            }
        }
        return;
    }
    if meta.has_name(sym::cfg_attr)
        && let Some(items) = meta.meta_item_list()
        && let Some((_cond, targets)) = items.split_first()
    {
        for target in targets {
            if let Some(sub) = target.meta_item() {
                collect_forbidden_clippy_suppressions(sub, out);
            }
        }
    }
}

struct CfgTestWalker<'a, 'cx> {
    cx: &'a EarlyContext<'cx>,
    in_test_mod: bool,
    in_test_fn: bool,
}

impl CfgTestWalker<'_, '_> {
    /// Reports a `#[cfg(test)]` or `#[cfg_attr(test, ...)]` in `attrs` unless macro-generated.
    fn report(&self, attrs: &[ast::Attribute], node_span: Span, message: &str, help: &str) {
        if let Some(attr_span) = ast_has_cfg_test(attrs)
            && !attr_span.from_expansion()
            && !node_span.from_expansion()
        {
            emit_ast_lint(
                self.cx,
                CFG_TEST_IN_PROD,
                attr_span,
                message,
                Some(help.into()),
            );
        }
    }

    fn check_struct_fields(&self, fields: &[ast::FieldDef]) {
        if self.in_test_mod {
            return;
        }
        for field in fields {
            self.report(
                &field.attrs,
                field.span,
                "`#[cfg(test)]` is not allowed on a production struct field",
                TYPE_HELP,
            );
        }
    }

    fn visit_item_inner(&mut self, item: &ast::Item) {
        let prev_mod = self.in_test_mod;
        let prev_fn = self.in_test_fn;

        match &item.kind {
            ast::ItemKind::Mod(..) => {
                if ast_has_cfg_test_gate(&item.attrs) {
                    self.in_test_mod = true;
                }
            }
            ast::ItemKind::Fn(..) => {
                if ast_has_cfg_test_gate(&item.attrs) || ast_has_test_attr(&item.attrs) {
                    self.in_test_fn = true;
                }
            }
            ast::ItemKind::Struct(_, _, vd) => self.check_struct_fields(vd.fields()),
            ast::ItemKind::Enum(_, _, enum_def) if !self.in_test_mod => {
                for variant in &enum_def.variants {
                    self.report(
                        &variant.attrs,
                        variant.span,
                        "`#[cfg(test)]` is not allowed on a production enum variant",
                        TYPE_HELP,
                    );
                    self.check_struct_fields(variant.data.fields());
                }
            }
            _ => {}
        }
        visit::walk_item(self, item);

        self.in_test_mod = prev_mod;
        self.in_test_fn = prev_fn;
    }
}

impl<'ast> Visitor<'ast> for CfgTestWalker<'_, '_> {
    fn visit_attribute(&mut self, attr: &'ast ast::Attribute) {
        if !attr.span.from_expansion() {
            if ast_has_cfg_attr_dylint_suppression(attr) {
                emit_ast_lint(
                    self.cx,
                    FORBID_DYLINT_SUPPRESSION,
                    attr.span,
                    "`#[cfg_attr(dylint_lib = \"milp_dylint\", ...)]` lint suppression is not allowed",
                    Some(DYLINT_SUPPRESSION_HELP.into()),
                );
            } else if !self.in_test_mod && !self.in_test_fn {
                if ast_has_cfg_attr_not_test_suppression(attr) {
                    emit_ast_lint(
                        self.cx,
                        CFG_TEST_IN_PROD,
                        attr.span,
                        "`#[cfg_attr(not(test), expect|allow(...))]` is not allowed in production code",
                        Some(NOT_TEST_HELP.into()),
                    );
                } else if let Some(meta) = attr.meta() {
                    let mut hits = Vec::new();
                    collect_forbidden_clippy_suppressions(&meta, &mut hits);
                    for lint_name in hits {
                        emit_ast_lint(
                            self.cx,
                            CFG_TEST_IN_PROD,
                            attr.span,
                            format!(
                                "suppressing `clippy::{lint_name}` is not allowed in production code"
                            ),
                            Some(CLIPPY_SUPPRESSION_HELP.into()),
                        );
                    }
                }
            }
        }
        visit::walk_attribute(self, attr);
    }

    fn visit_item(&mut self, item: &'ast ast::Item) {
        self.visit_item_inner(item);
    }

    fn visit_assoc_item(&mut self, item: &'ast ast::AssocItem, ctxt: ast::visit::AssocCtxt) {
        let prev_fn = self.in_test_fn;
        if matches!(item.kind, ast::AssocItemKind::Fn(..))
            && (ast_has_cfg_test_gate(&item.attrs) || ast_has_test_attr(&item.attrs))
        {
            self.in_test_fn = true;
        }
        visit::walk_assoc_item(self, item, ctxt);
        self.in_test_fn = prev_fn;
    }

    fn visit_stmt(&mut self, stmt: &'ast ast::Stmt) {
        if !self.in_test_mod && !self.in_test_fn {
            let attrs: &[ast::Attribute] = match &stmt.kind {
                ast::StmtKind::Let(local) => &local.attrs,
                ast::StmtKind::MacCall(mac_stmt) => &mac_stmt.attrs,
                // `Expr`, `Semi`, and `Item` are checked in `visit_expr` / `visit_item`.
                _ => &[],
            };
            self.report(
                attrs,
                stmt.span,
                "`#[cfg(test)]` is not allowed on a statement inside a non-test function",
                LOGIC_HELP,
            );
        }
        visit::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &'ast ast::Expr) {
        if !self.in_test_mod && !self.in_test_fn {
            self.report(
                &expr.attrs,
                expr.span,
                "`#[cfg(test)]` is not allowed on an expression inside a non-test function",
                LOGIC_HELP,
            );
        }
        visit::walk_expr(self, expr);
    }
}

impl EarlyLintPass for CfgTestInProd {
    fn check_crate(&mut self, cx: &EarlyContext<'_>, krate: &ast::Crate) {
        let mut walker = CfgTestWalker {
            cx,
            in_test_mod: false,
            in_test_fn: false,
        };
        visit::walk_crate(&mut walker, krate);
    }
}
